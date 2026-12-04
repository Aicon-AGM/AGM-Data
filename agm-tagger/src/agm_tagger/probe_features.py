"""Offline image inference for the structure, style, identity and OCR probes."""
from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image


def _path(config, key, *, directory=False):
    value = config.get(key)
    if not value:
        raise ValueError(f"missing path: {key}")
    path = Path(value).expanduser()
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(f"{key} not found: {path}")
    return path


def foreground(inputs, size):
    with Image.open(_path(inputs, "foreground")) as source:
        if source.size != size:
            raise ValueError("foreground mask and display image sizes differ")
        pixels = np.asarray(source.convert("L"))
        if not np.isin(pixels, [0, 1, 255]).all():
            raise ValueError("expected a binary foreground mask")
        mask = pixels != 0
    if not mask.any() or mask.all():
        raise ValueError("mask must contain foreground and background")
    return mask


def _unit(value, expected):
    value = np.asarray(value, dtype=np.float32).reshape(-1)
    if value.size != expected or not np.isfinite(value).all():
        raise ValueError(f"expected {expected} finite embedding values, got shape {value.shape}")
    norm = float(np.linalg.norm(value))
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("unusable zero or non-finite embedding")
    return (value / norm).tolist()


def _dinov2(image, config, key, width, *, full_frame=False):
    model_dir = _path(config, key, directory=True)
    import torch
    from transformers import AutoImageProcessor, AutoModel

    device = config.get("device", "cpu")
    processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True, use_fast=False)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval().to(device)
    cfg = model.config
    if cfg.model_type != "dinov2" or cfg.hidden_size != width:
        raise ValueError(f"expected DINOv2 without registers, hidden size {width}")
    options = {}
    if full_frame:
        size = processor.crop_size
        image = image.resize((size["width"], size["height"]), Image.Resampling.BICUBIC)
        options = {"do_resize": False, "do_center_crop": False}
    pixels = processor(images=image, return_tensors="pt", **options).pixel_values.to(device)
    height, cols = (length // cfg.patch_size for length in pixels.shape[-2:])
    with torch.inference_mode():
        tokens = model(pixel_values=pixels).last_hidden_state[0].float().cpu().numpy()
    if tokens.shape != (1 + height * cols, width):
        raise ValueError("unexpected DINOv2 token layout")
    return tokens[0], tokens[1:].reshape(height, cols, width)


def _structure(image, config):
    _, patches = _dinov2(image, config, "model_dir", 1024)
    # The spatial tensor is retained. A mean of these standardized tokens is zero.
    centered = patches - patches.mean(axis=(0, 1))
    standardized = centered / np.maximum(patches.std(axis=(0, 1)), 1e-6)
    if not np.isfinite(standardized).all():
        raise ValueError("non-finite spatial features")
    # Retain a fixed, row-major 4×4 grid for comparisons across processor sizes.
    grid = np.stack([cell.mean(axis=(0, 1)) for rows in np.array_split(standardized, 4)
                     for cell in np.array_split(rows, 4, axis=1)])
    return {"ada_dinov2_vec": _unit(standardized.max(axis=(0, 1)), 1024),
            "spatial_dino_vec": grid.ravel().tolist()}, {}


def _style(image, config):
    checkpoint = _path(config, "checkpoint")
    version = "tomg-group-umd/CSD-ViT-L@5bc26a6f/style768"
    if config.get("backend_version", version) != version:
        raise ValueError(f"backend_version must match the pinned weights: {version}")
    import torch
    from clip.model import VisionTransformer
    from torchvision import transforms as T

    # Original CSD ViT-L/14 forward uses the OpenAI CLIP visual transformer with
    # backbone.proj removed, followed by its separately trained style projection.
    # This exact upstream release also serializes an argparse.Namespace and NumPy
    # optimizer metadata. Authenticate its bytes before opening the legacy pickle.
    with checkpoint.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != "40e92fad63a361b8136100cd234c42d401ef9b34ff1748234318929ebcc7e7a1":
        raise ValueError("CSD checkpoint differs from the pinned official CSD-ViT-L release")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = state.get("model_state_dict", state)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    with torch.device("meta"):
        model = VisionTransformer(input_resolution=224, patch_size=14, width=1024, layers=24,
                                  heads=16, output_dim=768)
    model.proj = None
    model.load_state_dict({k.removeprefix("backbone."): v for k, v in state.items()
                           if k.startswith("backbone.")}, strict=True, assign=True)
    style_proj = state["last_layer_style"]
    if tuple(style_proj.shape) != (1024, 768):
        raise ValueError(f"unexpected CSD ViT-L style projection {style_proj.shape}")
    device = config.get("device", "cpu")
    model.eval().to(device=device, dtype=torch.float32)
    preprocess = T.Compose([T.Resize(224, T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                            T.ToTensor(), T.Normalize((.48145466, .4578275, .40821073),
                                                       (.26862954, .26130258, .27577711))])
    with torch.inference_mode():
        vec = model(preprocess(image).unsqueeze(0).to(device)) @ style_proj.float().to(device)
    return {"pos_free_style_vec": _unit(vec.float().cpu().numpy(), 768),
            "backend_version": version}, {}


def _bbox(points, size):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not np.isfinite(points).all():
        raise ValueError("invalid non-finite bounding box")
    lo = np.clip(points.min(axis=0) / size, 0, 1)
    hi = np.clip(points.max(axis=0) / size, 0, 1)
    if np.any(lo >= hi):
        raise ValueError("empty bounding box")
    return tuple(np.concatenate([lo, hi]).tolist())


def _faces(image, config):
    root = _path(config, "insightface_root", directory=True)
    pack = config.get("insightface_pack", "buffalo_l")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", pack) or not list((root / "models" / pack).glob("*.onnx")):
        raise FileNotFoundError(f"InsightFace model pack missing under {root}/models")
    import onnxruntime as ort
    from insightface.app import FaceAnalysis

    device = config.get("device", "cpu")
    gpu = str(device).startswith("cuda")
    if gpu and "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CUDA provider unavailable in onnxruntime")
    gpu_id = int(device.split(":")[1]) if gpu and ":" in device else 0
    providers = [("CUDAExecutionProvider", {"device_id": gpu_id}), "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
    model = FaceAnalysis(name=pack, root=str(root), allowed_modules=["detection", "recognition"],
                         providers=providers)
    if not {"detection", "recognition"} <= set(model.models):
        raise ValueError("InsightFace pack lacks detection or recognition weights")
    model.prepare(ctx_id=gpu_id if gpu else -1, det_size=(640, 640))
    return [{"bbox_norm": _bbox(face.bbox, image.size), "vec": _unit(face.normed_embedding, 512)}
            for face in model.get(np.asarray(image)[:, :, ::-1].copy())]


def _copy_vec(image, config):
    weights = _path(config, "sscd_checkpoint")
    import torch
    from torchvision import transforms as T

    device = config.get("device", "cpu")
    model = torch.jit.load(str(weights), map_location=device).eval()
    transform = T.Compose([T.Resize([320, 320]), T.ToTensor(),
                           T.Normalize([.485, .456, .406], [.229, .224, .225])])
    with torch.inference_mode():
        vec = model(transform(image).unsqueeze(0).to(device))
    return _unit(vec.float().cpu().numpy(), 512)


def _identity(image, config, inputs):
    mask = foreground(inputs, image.size)
    if (~mask).mean() < .02:
        raise ValueError("less than 2% visible background for scene embedding")
    bg = np.array(image)
    bg[mask] = (124, 116, 104)  # Rounded ImageNet mean, neutral after preprocessing.
    cls, _ = _dinov2(Image.fromarray(bg), config, "scene_model_dir", 768, full_frame=True)
    return {"face_embeddings": _faces(image, config), "sscd_copy_vec": _copy_vec(image, config),
            "bg_scene_vec": _unit(cls, 768)}, {}


def _exif(path, config):
    mode = config.get("exif_backend", "pillow")
    if mode == "exiftool":
        tool = shutil.which(config.get("exiftool", "exiftool"))
        if not tool:
            raise FileNotFoundError("exiftool executable missing")
        result = subprocess.run([tool, "-j", "-G1", "-n", "-EXIF:All", str(path.resolve())],
                                check=True, capture_output=True, timeout=60)
        record = json.loads(result.stdout)[0]
        record.pop("SourceFile", None)
        if "ExifTool:Error" in record or "Error" in record:
            raise ValueError("ExifTool reported an error")
        return record
    if mode != "pillow":
        raise ValueError(f"unexpected EXIF backend {mode}")
    def serial(value):
        if isinstance(value, bytes):
            return {"hex": value.hex()}
        if isinstance(value, (tuple, list)):
            return [serial(item) for item in value]
        if isinstance(value, dict):
            return {str(k): serial(v) for k, v in value.items()}
        if isinstance(value, (str, int, bool)) or value is None:
            return value
        return str(value)

    with Image.open(path) as original:
        exif = original.getexif()
        result = {"IFD0:" + ExifTags.TAGS.get(k, str(k)): serial(v) for k, v in exif.items()}
        for key, label, names in [(34665, "ExifIFD", ExifTags.TAGS), (34853, "GPS", ExifTags.GPSTAGS)]:
            if key in exif:
                for k, v in exif.get_ifd(key).items():
                    result[f"{label}:{names.get(k, k)}"] = serial(v)
        return result


def _ocr_boxes(image, config):
    det = _path(config, "detection_dir", directory=True)
    rec = _path(config, "recognition_dir", directory=True)
    # PaddleX 3.3.x otherwise probes model hosting sites even with local weights.
    os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from paddleocr import PaddleOCR

    device = str(config.get("device", "cpu")).replace("cuda", "gpu")
    model = PaddleOCR(text_detection_model_name=config.get("detection_name", "PP-OCRv4_server_det"),
                      text_recognition_model_name=config.get("recognition_name", "PP-OCRv4_server_rec"),
                      text_detection_model_dir=str(det), text_recognition_model_dir=str(rec),
                      use_doc_orientation_classify=False, use_doc_unwarping=False,
                      use_textline_orientation=False, device=device)
    pages = list(model.predict(np.asarray(image)[:, :, ::-1].copy()))
    if len(pages) != 1:
        raise ValueError(f"expected one OCR result, got {len(pages)}")
    page = pages[0]
    return [{"text": text, "bbox_norm": _bbox(poly, image.size), "conf": float(score)}
            for text, poly, score in zip(page["rec_texts"], page["rec_polys"], page["rec_scores"], strict=True)
            if text.strip()]


def _ocr(image, config, inputs):
    exif = _exif(_path(inputs, "image_path"), config)
    boxes = _ocr_boxes(image, config)
    def reviewed_pattern_matches(key):
        patterns = [re.compile(expr, re.IGNORECASE) for expr in config.get(key, [])]
        for box in boxes:
            if box["conf"] >= config.get("pattern_min_confidence", .9):
                if any(p.search(box["text"]) for p in patterns):
                    return True
        return None
    return {"ocr_boxes": boxes, "has_magazine_typography": reviewed_pattern_matches("magazine_patterns"),
            "has_watermark": reviewed_pattern_matches("watermark_patterns"), "raw_exif_dict": exif}, {}


def run(operator: str, image: Image.Image, out: Path, config: dict, inputs: dict):
    """Run a single operator on display-oriented RGB pixels, with local checkpoints."""
    if image.mode != "RGB":
        raise ValueError("expected display-oriented RGB image")
    if operator == "OP-08":
        return _structure(image, config)
    if operator == "OP-09":
        return _style(image, config)
    if operator == "OP-10":
        return _identity(image, config, inputs)
    if operator == "OP-11":
        from .probe_boundary import boundary
        return boundary(image, out, config, foreground(inputs, image.size))
    if operator == "OP-12":
        return _ocr(image, config, inputs)
    raise ValueError(f"unsupported operator: {operator}")

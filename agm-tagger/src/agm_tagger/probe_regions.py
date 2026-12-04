"""Local-weight image operators. All rasters use the orientation of the supplied RGB image."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

VERSION = "agm-regions-1"


def _json(out, name, value):
    (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _weight(config, key="weights"):
    if not config.get(key):
        raise ValueError(f"configure a local path for {key}")
    return str(Path(config[key]).expanduser().resolve(strict=True))


def _device(config):
    import torch

    device = torch.device(config.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA device is unavailable")
    return device


def _unit(value, key):
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError(f"{key} must lie in [0,1]")
    return value


def _mask(path, size):
    if path is None:
        return None
    with Image.open(path) as im:
        if im.size != size:
            raise ValueError(f"mask size {im.size} differs from RGB size {size}")
        a = np.asarray(im.convert("L"))
    if not np.isin(a, [0, 1, 255]).all():
        raise ValueError("expected a full-size binary foreground mask")
    return a != 0


def _lap(image):
    # Four-neighbour Laplacian in 8-bit display luminance units.
    y = np.asarray(image.convert("L"), dtype=np.float32)
    p = np.pad(y, 1, mode="edge")
    return p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1] - 4 * y


def _interior(m):
    p = np.pad(m, 1, constant_values=False)
    return m & p[1:-1, :-2] & p[1:-1, 2:] & p[:-2, 1:-1] & p[2:, 1:-1]


def _relative_depth(image, config):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    path, device = _weight(config), _device(config)
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    network = AutoModelForDepthEstimation.from_pretrained(path, local_files_only=True).eval().to(device)
    with torch.inference_mode():
        prediction = network(**processor(images=image, return_tensors="pt").to(device))
        result = processor.post_process_depth_estimation(prediction, target_sizes=[image.size[::-1]])[0]
    return result["predicted_depth"].detach().float().cpu().numpy()


def _depth(image, out, config, inputs):
    import OpenEXR

    foreground = _mask(inputs.get("foreground_mask"), image.size)
    depth = np.ascontiguousarray(_relative_depth(image, config), dtype=np.float32)
    if depth.shape != image.size[::-1] or not np.isfinite(depth).all():
        raise ValueError("invalid depth model output")
    OpenEXR.File({}, {"Z": depth}).write(str(out / "depth.exr"))
    low, high = np.percentile(depth, [1, 99])
    display = np.zeros_like(depth) if high == low else np.clip((depth - low) / (high - low), 0, 1)
    Image.fromarray((display * 255).astype(np.uint8)).save(out / "depth.webp", lossless=True)
    payload = dict(depth_map_uri="depth.exr", depth_preview_webp="depth.webp", fg_bg_depth_sep=None,
                   fg_lap_sharpness=None, bg_lap_sharpness=None, est_bokeh_radius_px=None)
    if foreground is not None:
        lap = _lap(image)
        if foreground.any() and (~foreground).any():
            payload["fg_bg_depth_sep"] = float(np.median(depth[foreground]) - np.median(depth[~foreground]))
        for region, name in [(foreground, "fg"), (~foreground, "bg")]:
            support = _interior(region)
            if support.sum() >= 2:
                payload[f"{name}_lap_sharpness"] = float(lap[support].var(dtype=np.float64))
    return payload, {"depth_map": "depth.exr", "depth_preview": "depth.webp"}


def _segformer(image, config):
    import torch
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    path, device = _weight(config), _device(config)
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    model = AutoModelForSemanticSegmentation.from_pretrained(path, local_files_only=True).eval().to(device)
    with torch.inference_mode():
        prediction = model(**processor(images=image, return_tensors="pt").to(device))
        labels = processor.post_process_semantic_segmentation(prediction, target_sizes=[image.size[::-1]])[0]
    return labels.cpu().numpy(), {int(i): n for i, n in model.config.id2label.items()}


_LIP = ("Background", "Hat", "Hair", "Glove", "Sunglasses", "Upper-clothes", "Dress", "Coat",
        "Socks", "Pants", "Jumpsuits", "Scarf", "Skirt", "Face", "Left-arm", "Right-arm",
        "Left-leg", "Right-leg", "Left-shoe", "Right-shoe")


def _schp(image, config):
    # The author's utility expects folders and a visible CUDA index; isolate single-image I/O.
    device = _device(config)
    if device.type != "cuda":
        raise ValueError("official SCHP simple_extractor requires CUDA")
    root, weights = Path(_weight(config, "repo")), _weight(config)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp, "input"), Path(tmp, "output")
        src.mkdir()
        dst.mkdir()
        image.save(src / "frame.png")
        cmd = [sys.executable, str(root / "simple_extractor.py"), "--dataset", "lip", "--model-restore",
               weights, "--gpu", str(device.index or 0), "--input-dir", str(src), "--output-dir", str(dst)]
        subprocess.run(cmd, cwd=root, check=True)
        with Image.open(dst / "frame.png") as label_image:
            labels = np.array(label_image)
    return labels, dict(enumerate(_LIP))


_PARTS = {
    "face": {"face"}, "hair": {"hair"}, "hands": {"left-hand", "right-hand", "hand", "hands"},
    "skin": {"skin"}, "upper": {"upper-clothes"}, "lower": {"pants", "skirt"},
    "outer": {"coat", "outerwear"}, "accessory": {"hat", "sunglasses", "scarf", "bag", "belt", "glove"},
    "one_piece": {"jumpsuits", "dress"}, "footwear": {"socks", "left-shoe", "right-shoe"},
    "arms": {"left-arm", "right-arm"}, "legs": {"left-leg", "right-leg"},
}


def _rle(mask):
    """Alternating run lengths in row-major order, beginning with zeros."""
    values = mask.ravel(order="C")
    changes = np.flatnonzero(values[:-1] != values[1:]) + 1
    counts = np.diff(np.r_[0, changes, values.size]).tolist()
    if values[0]:
        counts.insert(0, 0)
    return counts


def _components(m, min_area):
    import cv2

    n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    for idx in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[idx])
        if area >= min_area:
            yield (x, y, x + w, y + h), idx, labels


def _sam_foreground(image, fg, config):
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    settings = config["sam2"]
    device = _device(config)
    network = build_sam2(settings.get("model_config", "configs/sam2.1/sam2.1_hiera_l.yaml"),
                         _weight(settings), device=str(device))
    refined, report = fg.copy(), []
    with torch.inference_mode():
        predictor = SAM2ImagePredictor(network)
        predictor.set_image(np.asarray(image))
        accepted = []
        removed = np.zeros_like(fg)
        for (x, y, x2, y2), idx, labels in _components(fg, max(64, int(fg.size * 0.001))):
            original = labels == idx
            masks, _, _ = predictor.predict(box=np.array([x, y, x2 - 1, y2 - 1]), multimask_output=True)
            overlaps = [float(np.sum(m & original) / np.sum(m | original)) for m in masks.astype(bool)]
            k = int(np.argmax(overlaps))
            keep = overlaps[k] >= _unit(settings.get("min_iou", 0.5), "sam2.min_iou")
            report.append({"box_xyxy": [x, y, x2, y2], "agreement_iou": overlaps[k], "refined": keep})
            if keep:
                removed |= original
                accepted.append(masks[k].astype(bool))
        refined &= ~removed
        for mask in accepted:
            refined |= mask
    return refined, report


def _segments(image, out, config, inputs):
    import pyarrow as pa
    import pyarrow.parquet as pq

    backend = config.get("backend", "segformer")
    labels, names = {"segformer": _segformer, "schp_lip": _schp}[backend](image, config)
    if labels.ndim != 2 or labels.shape != image.size[::-1] or not set(np.unique(labels)).issubset(names):
        raise ValueError("invalid parsing map or unknown class index")
    categories = {v.strip().lower().replace("_", "-"): k for k, v in names.items()}
    if not {"background", "face", "hair", "left-arm", "right-arm", "left-leg", "right-leg"} <= categories.keys():
        raise ValueError("configured parser lacks background and body-part categories")
    fg = labels != categories["background"]
    evidence = dict(parser=backend, original_classes=names, unsupported=[], sam2_components=[])
    if config.get("sam2"):
        fg, evidence["sam2_components"] = _sam_foreground(image, fg, config)
    masks = {"fg": fg, "bg": ~fg}
    for part, aliases in _PARTS.items():
        ids = [categories[n] for n in sorted(aliases & categories.keys())]
        if ids:
            masks[part] = np.isin(labels, ids) & fg
        else:
            evidence["unsupported"].append(part)
    schema = pa.schema([("name", pa.string()), ("width", pa.int32()), ("height", pa.int32()),
                        ("counts", pa.list_(pa.int64()))], metadata={b"layout": b"C row-major; zero run first"})
    rows = [dict(name=n, width=image.width, height=image.height, counts=_rle(m)) for n, m in masks.items()]
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out / "masks.parquet")
    Image.fromarray(fg.astype(np.uint8) * 255).save(out / "foreground.png")
    _json(out, "parsing.json", evidence)
    artifacts = {"foreground_mask": "foreground.png", "masks": "masks.parquet", "parsing": "parsing.json"}
    if "hands" in masks:
        Image.fromarray(masks["hands"].astype(np.uint8) * 255).save(out / "hands.png")
        artifacts["hands"] = "hands.png"
    return {"masks_parquet_uri": "masks.parquet", "subject_area_ratio": float(fg.mean()),
            "part_area_map": {k: float(v.mean()) for k, v in masks.items()}}, artifacts


def _norm_box(box, size):
    w, h = size
    a = np.asarray(box, dtype=float)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError("invalid xyxy box")
    a = np.clip(a / [w, h, w, h], 0, 1)
    return a.tolist() if a[0] < a[2] and a[1] < a[3] else None


def _ground(image, out, config, inputs):
    phrases = inputs.get("phrases")
    if phrases == [] and inputs.get("explicit_queries") is True:
        _json(out, "queries.json", {"queries": [], "status": "no_candidate_queries"})
        image.save(out / "boxes.webp", lossless=True)
        return {"grounded_entities": []}, {"queries": "queries.json", "boxes": "boxes.webp"}
    if not isinstance(phrases, list) or not phrases or any(not isinstance(p, str) or not p.strip(" .") for p in phrases):
        raise ValueError("OP-06 needs one or more nonempty phrases")
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    threshold = _unit(config.get("threshold", .30), "threshold")
    text_threshold = _unit(config.get("text_threshold", .25), "text_threshold")
    path, device = _weight(config), _device(config)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    network = AutoModelForZeroShotObjectDetection.from_pretrained(path, local_files_only=True).eval().to(device)
    detections, queries = [], []
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    with torch.inference_mode():
        for phrase in dict.fromkeys(p.strip() for p in phrases):
            query = phrase.lower().rstrip(".") + "."
            batch = processor(images=image, text=query, return_tensors="pt").to(device)
            output = processor.post_process_grounded_object_detection(
                network(**batch), input_ids=batch["input_ids"], threshold=threshold, text_threshold=text_threshold,
                target_sizes=[image.size[::-1]])[0]
            first = len(detections)
            hits = []
            for box, score, matched in zip(output["boxes"].cpu().tolist(), output["scores"].cpu().tolist(),
                                           output["text_labels"], strict=True):
                bb = _norm_box(box, image.size)
                if bb is None or not matched.strip():
                    continue
                detections.append(dict(phrase=phrase, bbox_norm=bb, conf=score, mask_iou=None))
                hits.append({"matched_tokens": matched, "bbox_norm": bb})
                draw.rectangle(tuple(np.array(bb) * (list(image.size) * 2)), outline="yellow", width=2)
            queries.append({"phrase": phrase, "query": query, "count": len(detections) - first, "hits": hits})
    _json(out, "queries.json", dict(queries=queries, threshold=threshold, text_threshold=text_threshold))
    preview.save(out / "boxes.webp", lossless=True)
    return {"grounded_entities": detections}, {"queries": "queries.json", "boxes": "boxes.webp"}


def _onnx_backend(cls, weights, size, device, **extra):
    import onnxruntime as ort

    provider = "CUDAExecutionProvider" if device.startswith("cuda") else "CPUExecutionProvider"
    if provider not in ort.get_available_providers():
        raise ValueError(f"onnxruntime provider unavailable: {provider}")
    model = cls(weights, model_input_size=size, backend="onnxruntime", device=device, **extra)
    if provider not in model.session.get_providers():
        raise RuntimeError(f"onnxruntime did not activate {provider}")
    return model


def _person_boxes(image, bgr, fg, config, inputs):
    if "person_boxes" in inputs:
        boxes = np.asarray(inputs["person_boxes"], dtype=float).reshape(-1, 4)
        if not np.isfinite(boxes).all() or np.any(boxes < 0) or np.any(boxes > 1) or np.any(boxes[:, :2] >= boxes[:, 2:]):
            raise ValueError("person_boxes expects normalized xyxy boxes")
        return (boxes * (list(image.size) * 2)).tolist(), "provided"
    if config.get("detector_weights"):
        from rtmlib import YOLOX

        detector = _onnx_backend(YOLOX, _weight(config, "detector_weights"),
                                 tuple(config.get("detector_input_size", [640, 640])), config.get("device", "cuda"))
        return np.asarray(detector(bgr), dtype=float).reshape(-1, 4).tolist(), "yolox"
    if fg is None:
        raise ValueError("configure YOLOX detector_weights, run OP-05 first, or supply person_boxes")
    return [box for box, _, _ in _components(fg, max(64, int(fg.size * .005)))], "foreground_components"


def _pose_predictions(bgr, boxes, config):
    path = _weight(config)
    backend = config.get("backend", "rtmw_onnx")
    if backend == "rtmw_onnx":
        from rtmlib import RTMPose

        pose = _onnx_backend(RTMPose, path, tuple(config.get("pose_input_size", [288, 384])),
                             config.get("device", "cuda"), to_openpose=False)
        if not boxes:
            return []
        xy, score = pose(bgr, bboxes=boxes)
        return list(zip(xy, score, strict=True))
    if backend == "rtmw_mmpose":
        from mmpose.apis import inference_topdown, init_model

        pose = init_model(_weight(config, "pose_config"), path, device=str(_device(config)))
        if not boxes:
            return []
        predictions = inference_topdown(pose, bgr, bboxes=np.asarray(boxes, np.float32), bbox_format="xyxy")
        return [(p.pred_instances.keypoints[0], p.pred_instances.keypoint_scores[0]) for p in predictions]
    raise ValueError(f"unsupported body-pose backend: {backend}")


def _hand_sharpness(box, fg, depth, lap):
    if fg is None or depth is None:
        return None, {}
    height, width = depth.shape
    x, y, r, b = np.array(box) * [width, height, width, height]
    def rect(x0, y0, x1, y1):
        m = np.zeros((height, width), bool)
        m[max(0, math.floor(y0)):min(height, math.ceil(y1)),
          max(0, math.floor(x0)):min(width, math.ceil(x1))] = True
        return m
    hand = rect(x, y, r, b)
    ring = rect(x - (r-x), y - (b-y), r + (r-x), b + (b-y)) & ~hand
    hand = _interior(hand & fg)
    if hand.sum() < 16:
        return None, {"hand_pixels": int(hand.sum())}
    lo, hi = np.percentile(depth[hand], [10, 90])
    samples = _interior(ring & fg) & (depth >= lo) & (depth <= hi)
    stats = {"hand_pixels": int(hand.sum()), "same_depth_reference_pixels": int(samples.sum())}
    if samples.sum() < 16:
        return None, stats
    hand_var, ref_var = float(lap[hand].var(dtype=np.float64)), float(lap[samples].var(dtype=np.float64))
    stats.update(hand_lap_variance=hand_var, reference_lap_variance=ref_var)
    return (ref_var / hand_var if hand_var > 0 else None), stats


def _meshes(out, bgr, hands, details, config):
    """Write HaMeR vertices in the local MANO frame, flipping left x as in the original demo."""
    import torch
    from hamer.datasets.vitdet_dataset import ViTDetDataset
    from hamer.models import load_hamer
    from hamer.utils import recursive_to

    device, path = _device(config), _weight(config, "hamer_checkpoint")
    model, model_cfg = load_hamer(path)
    model = model.eval().to(device)
    h, w = bgr.shape[:2]
    boxes = np.array([hand["bbox_norm"] for hand in hands]) * [w, h, w, h]
    right = np.asarray([info["side"] == "right" for info in details], dtype=np.float32)
    ds = ViTDetDataset(model_cfg, bgr, boxes, right, rescale_factor=2.0)
    artifacts = {}
    with torch.inference_mode():
        for idx, batch in enumerate(torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)):
            verts = model(recursive_to(batch, device))["pred_vertices"][0].detach().float().cpu().numpy().copy()
            if verts.ndim != 2 or verts.shape[1] != 3 or not np.isfinite(verts).all():
                raise ValueError("invalid HaMeR predicted vertices")
            verts[:, 0] *= 2 * right[idx] - 1
            name = f"hand-{idx}-mano.npz"
            np.savez_compressed(out / name, vertices=verts, right=right[idx])
            artifacts[f"mesh_{idx}"] = name
            details[idx]["mesh"] = name
    return artifacts


def _hands(image, out, config, inputs):
    bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
    fg = _mask(inputs.get("foreground_mask"), image.size)
    depth = None
    if inputs.get("depth_map") is not None:
        import OpenEXR

        depth = OpenEXR.File(str(inputs["depth_map"])).channels()["Z"].pixels
        if depth.shape != image.size[::-1] or not np.isfinite(depth).all():
            raise ValueError("invalid OP-04 depth map")
    boxes, source = _person_boxes(image, bgr, fg, config, inputs)
    poses = _pose_predictions(bgr, boxes, config)
    if len(poses) != len(boxes):
        raise ValueError("RTMW pose/person count mismatch")
    threshold = float(config.get("keypoint_threshold", .5))
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("invalid raw SimCC response threshold")
    hands, evidence, unlocalized = [], [], []
    lap = _lap(image)
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    for person, (xy, score) in enumerate(poses):
        if xy.shape != (133, 2) or score.shape != (133,) or not np.isfinite(xy).all() or not np.isfinite(score).all():
            raise ValueError("expected RTMW 133 COCO WholeBody keypoints")
        for side, start in (("left", 91), ("right", 112)):
            points = xy[start:start+21]
            values = score[start:start+21]
            supported = (values >= threshold) & np.all(points >= 0, axis=1) & np.all(points < image.size, axis=1)
            data = {"person": person, "side": side, "xy_px": points.tolist(), "scores": values.tolist(),
                    "mean_raw_simcc_score": float(values.mean()),
                    "usable_keypoints": int(supported.sum())}
            if supported.sum() < 4:
                unlocalized.append(data)
                continue
            lo, hi = points[supported].min(axis=0), points[supported].max(axis=0)
            bb = _norm_box(np.r_[lo - .05 * (hi-lo), hi + .05 * (hi-lo)], image.size)
            if bb is None:
                unlocalized.append(data)
                continue
            idx = len(hands)
            ratio, data["local_comparison"] = _hand_sharpness(bb, fg, depth, lap)
            # RTMW SimCC peak responses may exceed 1. They are not calibrated probabilities.
            hands.append(dict(hand_idx=idx, bbox_norm=bb, kpt_conf=None,
                              mano_mesh_err=None, local_blur_ratio=ratio, hand_visibility_state=None))
            evidence.append(dict(hand_idx=idx, **data))
            draw.rectangle(tuple(np.array(bb) * (list(image.size) * 2)), outline="yellow", width=2)
            for x, y in points[supported]:
                draw.ellipse((x-2, y-2, x+2, y+2), fill="lime")
    artifacts = {"keypoints": "hands.json", "hand_preview": "hands.webp"}
    if config.get("hamer_checkpoint") and hands:
        artifacts.update(_meshes(out, bgr, hands, evidence, config))
    _json(out, "hands.json", dict(person_box_source=source, person_boxes_xyxy=boxes, hands=evidence,
                                   unlocalized=unlocalized, keypoint_threshold=threshold))
    preview.save(out / "hands.webp", lossless=True)
    return {"hands": hands}, artifacts


def run(operator: str, image: Image.Image, out: Path, config: dict, inputs: dict) -> tuple[dict, dict]:
    methods = {"OP-04": _depth, "OP-05": _segments, "OP-06": _ground, "OP-07": _hands}
    if operator not in methods or image.mode != "RGB":
        raise ValueError("expected OP-04..07 and an orientation-corrected RGB image")
    return methods[operator](image, out, config, inputs)

"""Run selected OP-04..12 on local files. All results are relative to a new run directory."""
import argparse
import hashlib
import importlib
from importlib import metadata
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageOps
from agm_tagger.models.probes import L1OperatorOutput

# Region masks and depth are available to later operators in the same run.
ORDER = ("OP-05", "OP-04", "OP-06", "OP-07", "OP-08", "OP-09", "OP-10", "OP-11", "OP-12")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
MODEL_KEYS = {"weights", "checkpoint", "model_dir", "scene_model_dir", "sscd_checkpoint",
              "insightface_root", "detection_dir", "recognition_dir", "bargainnet_checkpoint",
              "detector_weights", "pose_config", "hamer_checkpoint"}
MODEL_SUFFIXES = {".json", ".yaml", ".yml", ".txt", ".safetensors", ".onnx", ".pth", ".pt",
                  ".pdmodel", ".pdiparams", ".bin", ".pkl"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runtime_evidence(settings):
    files = set()
    def visit(options):
        for key, value in options.items():
            if isinstance(value, dict):
                visit(value)
            if key not in MODEL_KEYS or not isinstance(value, str):
                continue
            path = Path(value).expanduser()
            if path.is_dir():
                files.update(p for p in path.rglob("*") if p.is_file() and p.suffix in MODEL_SUFFIXES)
            elif path.is_file():
                files.add(path)
    visit(settings)
    versions = {}
    for name in ("Pillow", "numpy", "pydantic", "torch", "transformers", "paddleocr", "onnxruntime",
                 "onnxruntime-gpu", "pyarrow", "OpenEXR", "rtmlib", "insightface", "torchvision"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    import agm_tagger
    sources = [Path(__file__), *Path(agm_tagger.__file__).parent.glob("probe*.py")]
    return {"python": sys.version, "versions": versions, "code_sha256": {p.name: digest(p) for p in sources},
            "model_files_sha256": {str(p): digest(p) for p in sorted(files)}}


def run_one(op, image, asset_dir, config, inputs):
    module = "probe_regions" if op <= "OP-07" else "probe_features"
    worker = importlib.import_module("agm_tagger." + module)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=asset_dir) as tmp:
        stage = Path(tmp) / op
        stage.mkdir()
        payload, artifacts = worker.run(op, image, stage, config, inputs)
        report = L1OperatorOutput.model_validate({
            "operator_id": op, "operator_version": getattr(worker, "VERSION", "agm-image-probes-1"),
            "elapsed_ms": round((time.monotonic() - started) * 1000),
            "payload": payload, "artifact_uris": artifacts,
        }).model_dump(mode="json")
        files = {}
        for key, value in report["artifact_uris"].items():
            path = (stage / value).resolve()
            if Path(value).is_absolute() or not path.is_relative_to(stage) or not path.is_file():
                raise ValueError(f"artifact outside operator output or missing: {key}={value}")
            files[value] = digest(path)
        write_json(stage / "artifact_sha256.json", files)
        write_json(stage / "report.json", report)
        stage.rename(asset_dir / op)
    return report


def inspect_image(path, file_hash, asset_dir, config, operators, inputs):
    directory = asset_dir / file_hash
    directory.mkdir(exist_ok=False)
    results = {}
    inputs = {**inputs, "image_path": path}
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        for op in operators:
            try:
                if op in {"OP-10", "OP-11"} and "missing_foreground" in inputs and "foreground" not in inputs:
                    raise FileNotFoundError(f"missing OP-05 foreground mask: {inputs['missing_foreground']}")
                run_one(op, image, directory, config.get(op, {}), inputs)
                results[op] = {"status": "ok", "report": f"{file_hash}/{op}/report.json"}
                if op == "OP-05" and (directory / op / "foreground.png").is_file():
                    inputs["foreground"] = inputs["foreground_mask"] = directory / op / "foreground.png"
                    if (directory / op / "hands.png").is_file():
                        inputs["hands_mask"] = directory / op / "hands.png"
                if op == "OP-04" and (directory / op / "depth.exr").is_file():
                    inputs["depth_map"] = directory / op / "depth.exr"
            except Exception as exc:
                results[op] = {"status": "error", "type": type(exc).__name__, "message": str(exc)}
            print(f"{path.name} {op} {results[op]['status']}", flush=True)
            write_json(directory / "status.partial", results)
            os.replace(directory / "status.partial", directory / "status.json")
    return {"asset_id": "sha256:" + file_hash, "filename": path.name, "operators": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path, help="One image or a directory of images")
    parser.add_argument("--out", required=True, type=Path, help="A new output directory")
    parser.add_argument("--config", required=True, type=Path, help="JSON object keyed by OP-xx")
    parser.add_argument("--ops", nargs="+", choices=ORDER, required=True)
    queries = parser.add_mutually_exclusive_group()
    queries.add_argument("--phrase", action="append", default=[], help="Text candidate for OP-06 (repeatable)")
    queries.add_argument("--phrases-json", type=Path, help="Per-image candidates keyed by sha256:<digest>")
    masks = parser.add_mutually_exclusive_group()
    masks.add_argument("--foreground-mask", type=Path, help="Full-size binary foreground PNG for one image")
    masks.add_argument("--foreground-masks", type=Path,
                       help="Previous OP-05 run containing <image SHA-256>/OP-05/foreground.png folders")
    args = parser.parse_args(argv)
    src, out = args.image.resolve(), args.out.resolve()
    if not src.exists() or out.exists() or (src.is_dir() and out.is_relative_to(src)):
        parser.error("input must exist; output must be new and outside the input directory")
    if args.foreground_mask and (not src.is_file() or not args.foreground_mask.is_file()):
        parser.error("--foreground-mask requires one input image and an existing mask")
    if args.foreground_masks and not args.foreground_masks.is_dir():
        parser.error("--foreground-masks requires an existing OP-05 result directory")
    paths = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        parser.error("no images found")
    settings = read_json(args.config)
    if not isinstance(settings, dict) or set(settings) - set(ORDER) or any(not isinstance(v, dict) for v in settings.values()):
        parser.error("config must map OP-xx identifiers to option objects")
    phrases = read_json(args.phrases_json) if args.phrases_json else {}
    if not isinstance(phrases, dict) or any(not isinstance(v, list) or
        not all(isinstance(p, str) and p.strip() for p in v) for v in phrases.values()):
        parser.error("--phrases-json must map asset identifiers to lists of candidate strings")
    out.mkdir(parents=True, exist_ok=False)
    inputs = {"phrases": args.phrase}
    if args.foreground_mask:
        inputs["foreground"] = inputs["foreground_mask"] = args.foreground_mask.resolve()
    operators = [op for op in ORDER if op in args.ops]
    manifest = {"config_sha256": digest(args.config), "operators": operators, "phrases": args.phrase,
                "foreground_sha256": digest(args.foreground_mask) if args.foreground_mask else None,
                "assets": [], "duplicates": [], "errors": []}
    write_json(out / "config.json", settings)
    if args.phrases_json:
        write_json(out / "phrases.json", phrases)
    write_json(out / "runtime.json", runtime_evidence({op: settings.get(op, {}) for op in operators}))
    seen = set()
    failed = False
    for path in paths:
        try:
            key = digest(path)
            if key in seen:
                manifest["duplicates"].append({"file": str(path), "asset_id": "sha256:" + key})
                continue
            image_inputs = {**inputs, "phrases": phrases.get("sha256:" + key, args.phrase),
                            "explicit_queries": "sha256:" + key in phrases}
            if args.foreground_masks:
                mask = args.foreground_masks.resolve() / key / "OP-05" / "foreground.png"
                if mask.is_file():
                    image_inputs["foreground"] = image_inputs["foreground_mask"] = mask
                else:
                    image_inputs["missing_foreground"] = str(mask)
            row = inspect_image(path, key, out, settings, operators, image_inputs)
            if args.foreground_masks:
                row["foreground_sha256"] = digest(mask) if "foreground" in image_inputs else None
            seen.add(key)
            manifest["assets"].append(row)
            failed |= any(value["status"] != "ok" for value in row["operators"].values())
        except Exception as exc:
            failed = True
            manifest["errors"].append({"file": str(path), "message": str(exc)})
    write_json(out / "manifest.json", manifest)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

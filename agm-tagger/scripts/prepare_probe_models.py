"""Verify pinned weights for OP-07/08/09/10/12 and emit a run_image_probes configuration."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

OPS = ("OP-07", "OP-08", "OP-09", "OP-10", "OP-12")
LOCK = Path(__file__).resolve().parents[1] / "configs" / "cloud_probes.weights.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(path, expected):
    if not path.is_file():
        return False
    if "size" in expected and path.stat().st_size != expected["size"]:
        raise ValueError(f"size mismatch: {path}")
    if digest(path) != expected["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return True


def install_stream(stream, path, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with staged.open("wb") as writer:
            shutil.copyfileobj(stream, writer, length=1024 * 1024)
        verified(staged, expected)
        try:
            os.link(staged, path)  # Atomic publication, including concurrent downloads.
        except FileExistsError:
            verified(path, expected)
    finally:
        staged.unlink(missing_ok=True)


def extract_pending(archive, root, pending):
    with ZipFile(archive) as z:
        onnx = [i for i in z.infolist() if not i.is_dir() and i.filename.lower().endswith(".onnx")]
        for target in pending:
            name = Path(target["path"]).name
            candidates = [i for i in onnx if Path(i.filename).name == name]
            # OpenMMLab's single-graph SDK bundles may call their graph end2end.onnx.
            if not candidates and len(onnx) == 1:
                candidates = onnx
            if len(candidates) != 1:
                raise ValueError(f"cannot uniquely select {name} from {archive}")
            with z.open(candidates[0]) as stream:
                install_stream(stream, root / target["path"], target)


def prepare(asset, root, fetch):
    path = root / asset["path"]
    pending = [m for m in asset.get("members", []) if not verified(root / m["path"], m)]
    if "members" in asset and not pending:
        return
    if not verified(path, asset):
        if not fetch:
            raise FileNotFoundError(f"missing {path}; supply verified files or use --fetch")
        req = Request(asset["url"], headers={"User-Agent": "agm-tagger-models/1"})
        with urlopen(req, timeout=120) as response:
            install_stream(response, path, asset)
    if pending:
        extract_pending(path, root, pending)


def settings(root, ocr, device):
    return {
        "OP-07": {"backend": "rtmw_onnx", "device": "cpu", "weights": str(root / "rtmw.onnx"),
                  "detector_weights": str(root / "yolox.onnx"), "detector_input_size": [416, 416]},
        "OP-08": {"device": device, "model_dir": str(root / "dino-large")},
        "OP-09": {"device": device, "checkpoint": str(root / "csd/pytorch_model.bin"),
                  "backend_version": "tomg-group-umd/CSD-ViT-L@5bc26a6f/style768"},
        "OP-10": {"device": "cpu", "scene_model_dir": str(root / "dino-base"),
                  "sscd_checkpoint": str(root / "sscd.pt"), "insightface_root": str(root / "insightface"),
                  "insightface_pack": "antelopev2"},
        "OP-12": {"device": "cpu", "detection_dir": str(ocr / "PP-OCRv4_server_det"),
                  "recognition_dir": str(ocr / "PP-OCRv4_server_rec"), "exif_backend": "pillow",
                  "magazine_patterns": [], "watermark_patterns": []},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path, help="Model volume root")
    parser.add_argument("--ocr-models", type=Path, help="Optional separate PaddleOCR model root")
    parser.add_argument("--ops", nargs="+", choices=OPS, default=list(OPS))
    parser.add_argument("--fetch", action="store_true", help="Download missing files from pinned publisher URLs")
    parser.add_argument("--config", type=Path, help="Write a new config after verification")
    parser.add_argument("--device", default="cuda:0", help="Torch device for OP-08/09")
    args = parser.parse_args()
    root = args.models.expanduser().resolve()
    ocr = args.ocr_models.expanduser().resolve() if args.ocr_models else root
    if args.config and args.config.exists():
        parser.error(f"configuration already exists: {args.config}")
    for asset in json.loads(LOCK.read_text(encoding="utf-8")):
        if asset["op"] in args.ops:
            prepare(asset, ocr if asset["op"] == "OP-12" else root, args.fetch)
            targets = [m["path"] for m in asset.get("members", [asset])]
            print(f'{asset["op"]}: verified {", ".join(targets)}', flush=True)
    if args.config:
        config = {op: opts for op, opts in settings(root, ocr, args.device).items() if op in args.ops}
        args.config.parent.mkdir(parents=True, exist_ok=True)
        with args.config.open("x", encoding="utf-8") as writer:
            json.dump(config, writer, indent=2, ensure_ascii=False)
            writer.write("\n")


if __name__ == "__main__":
    main()

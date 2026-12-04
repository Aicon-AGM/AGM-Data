"""Run three CPU diagnostics, resuming verified image checkpoints after interruption."""

import argparse
from contextlib import contextmanager
from io import BytesIO
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from PIL import Image

from agm_tagger import optics
from agm_tagger.models import ShardReceipt

PROJECT = Path(__file__).resolve().parents[1]
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".tiff", ".tif", ".bmp"}


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_snapshot(staging):
    """Record the exact small source tree, including local edits, as a real Git commit."""
    sources = [Path("scripts/run_cpu_probes.py"), Path("src/agm_tagger/__init__.py"),
               Path("src/agm_tagger/optics.py"), Path("pyproject.toml")]
    sources.extend(sorted(p.relative_to(PROJECT) for p in (PROJECT / "src/agm_tagger/models").glob("*.py")))
    metadata = dict(os.environ, GIT_AUTHOR_NAME="AGM probe snapshot", GIT_COMMITTER_NAME="AGM probe snapshot",
                    GIT_AUTHOR_EMAIL="local@agm.invalid", GIT_COMMITTER_EMAIL="local@agm.invalid",
                    GIT_AUTHOR_DATE="2000-01-01T00:00:00Z", GIT_COMMITTER_DATE="2000-01-01T00:00:00Z")
    with tempfile.TemporaryDirectory(dir=staging) as workspace:
        root = Path(workspace)
        def git(*args):
            return subprocess.check_output(["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false",
                                            "-c", "core.hooksPath=.empty-hooks", "-c", "commit.gpgsign=false", *args],
                                           cwd=root, env=metadata, text=True).strip()
        for rel in sources:
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((PROJECT / rel).read_bytes())
        git("init", "-q", "-b", "main")
        git("add", "--", ".")
        git("commit", "-qm", "Snapshot exact AGM CPU diagnostic sources")
        commit = git("rev-parse", "HEAD")
        git("bundle", "create", str(staging / "pipeline_source.bundle"), "HEAD", "refs/heads/main")
    return commit


def read_image(path, *, keep=True):
    digest = hashlib.sha256()
    chunks = []
    size = 0
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
            size += len(block)
            if keep and size <= optics.MAX_INPUT_BYTES:
                chunks.append(block)
    return digest.hexdigest(), b"".join(chunks) if size <= optics.MAX_INPUT_BYTES else None


def sync_directory(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)
    sync_directory(path.parent)


@contextmanager
def exclusive_run(lock_path):
    # Both locks are released by the OS on process exit, including crashes.
    with lock_path.open("r+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("another CPU probe run owns this output") from exc
        yield


def checked_record(folder, digest):
    expected = json.loads((folder / "checkpoint.json").read_bytes())
    actual = {file.name: sha(file.read_bytes()) for file in folder.iterdir() if file.name != "checkpoint.json"}
    if "result.json" not in actual or actual != expected:
        raise ValueError(f"checkpoint integrity failure: {folder}")
    result = json.loads((folder / "result.json").read_bytes())
    if result["asset_id"] != "sha256:" + digest:
        raise ValueError(f"checkpoint image mismatch: {folder}")
    actual["checkpoint.json"] = sha((folder / "checkpoint.json").read_bytes())
    return result["status"], actual


def process_record(path, mask_path, entry, folder, commit, staging):
    digest, data = read_image(path)
    if digest != entry["sha256"]:
        raise ValueError(f"input changed while running: {path}")
    mask = None
    if mask_path:
        mask_digest, mask_data = read_image(mask_path)
        if mask_digest != entry["foreground_sha256"] or mask_data is None:
            raise ValueError(f"invalid or changed foreground mask: {mask_path}")
        with Image.open(BytesIO(mask_data)) as im:
            if im.format != "PNG":
                raise ValueError(f"foreground mask must be PNG: {mask_path}")
            mask = im.copy()
    with tempfile.TemporaryDirectory(dir=staging) as temp:
        record = Path(temp) / "record"
        record.mkdir()
        try:
            if data is None:
                raise optics.MeasurementUnavailable("input exceeds the byte limit")
            result = optics.run_image(data, record, folder, f"1.1.0+{commit[:12]}", foreground_mask=mask)
            status = "filtered" if result["unavailable"] else "ok"
        except optics.MeasurementUnavailable as exc:
            status = "dlq"
            result = {"asset_id": "sha256:" + digest, "error": str(exc)}
        result["status"] = status
        (record / "result.json").write_bytes(json_bytes(result))
        checksums = {}
        for file in sorted(record.iterdir()):
            with file.open("r+b") as stream:
                checksums[file.name] = sha(stream.read())
                os.fsync(stream.fileno())
        atomic_write(record / "checkpoint.json", json_bytes(checksums))
        folder.parent.mkdir(parents=True, exist_ok=True)
        sync_directory(folder.parent.parent)
        os.rename(record, folder)
        sync_directory(folder.parent)


def run_batch(source, target, *, foreground_mask=None, foreground_masks=None):
    source = source.resolve(strict=True)
    target = target.resolve()
    if target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError("input and output must not overlap")
    if foreground_mask and (source.is_dir() or foreground_masks):
        raise ValueError("a single foreground mask requires one input file")
    if foreground_masks and not foreground_masks.is_dir():
        raise FileNotFoundError(f"foreground mask directory not found: {foreground_masks}")
    if target.exists() and ((target / "receipt.json").exists() or not (target / ".agm-cpu-lock").is_file()):
        raise FileExistsError(f"completed or unrelated output already exists: {target}")
    if source.is_dir():
        files = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED
                       and p.resolve().is_relative_to(source))
    else:
        files = [source]
    if not files:
        raise ValueError("no supported images found")
    entries, masks = [], []
    for path in files:
        digest, _ = read_image(path, keep=False)
        entry = {"source": str(path.relative_to(source)) if source.is_dir() else path.name, "sha256": digest}
        mask = foreground_mask
        if foreground_masks:
            directory = foreground_masks / digest
            candidates = [p for p in (directory / "OP-05" / "foreground.png", directory / "foreground.png")
                          if p.is_file()]
            if len(candidates) == 2 and read_image(candidates[0], keep=False)[0] != read_image(candidates[1], keep=False)[0]:
                raise ValueError(f"conflicting foreground masks under {directory}")
            mask = candidates[0] if candidates else None
        if mask:
            entry["foreground_sha256"] = read_image(mask, keep=False)[0]
        entries.append(entry)
        masks.append(mask)
    inputs = json_bytes(entries)
    target.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=".tmp.agm.cpu.", dir=target.parent) as tmp:
        staging = Path(tmp)
        init = staging / "init"
        init.mkdir()
        commit = source_snapshot(init)
        config = {"operators": optics.OPERATORS, "max_color_axis": 768, "max_native_patch": 512, "max_motion_window": 256,
                  "numpy": version("numpy"), "pillow": version("pillow"), "python": sys.version.split()[0],
                  "pipeline_git_sha": commit}
        config_data = json_bytes(config)
        metadata = {"config.json": config_data, "inputs.json": inputs,
                    ".agm-cpu-location": str(target).encode(), ".agm-cpu-lock": b"1"}
        if not target.exists():
            for name, contents in metadata.items():
                atomic_write(init / name, contents)
            (init / "records").mkdir()
            sync_directory(init)
            os.rename(init, target)
            sync_directory(target.parent)
        with exclusive_run(target / ".agm-cpu-lock"):
            if (target / "receipt.json").exists():
                raise FileExistsError(f"completed output already exists: {target}")
            for name, contents in metadata.items():
                if name != ".agm-cpu-lock" and (target / name).read_bytes() != contents:
                    raise ValueError(f"resume mismatch in {name}; use a new output directory")
            outputs = {}
            counts = {"total": len(files), "ok": 0, "filtered": 0, "dlq": 0}
            for path, mask, entry in zip(files, masks, entries, strict=True):
                digest = entry["sha256"]
                folder = target / "records" / digest[:2] / digest
                if not folder.exists():
                    process_record(path, mask, entry, folder, commit, staging)
                status, checksums = checked_record(folder, digest)
                for name, checksum in checksums.items():
                    outputs[(folder / name).relative_to(target).as_posix()] = checksum
                counts[status] += 1
            output_index = json_bytes(outputs)
            atomic_write(target / "manifest_sha256.json", output_index)
            receipt = ShardReceipt(shard_id="cpu-op01-03", input_sha256=sha(inputs), output_sha256=sha(output_index),
                                   config_sha256=sha(config_data), counts=counts, pipeline_git_sha=commit,
                                   elapsed_ms=round(1000 * (time.perf_counter() - started)))
            atomic_write(target / "receipt.json", json_bytes(receipt.model_dump(mode="json")))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="one local file or a read-only image directory")
    parser.add_argument("--output", required=True, type=Path, help="new or interrupted output outside the input")
    masks = parser.add_mutually_exclusive_group()
    masks.add_argument("--foreground-mask", type=Path, help="OP-05 binary PNG for one input in displayed coordinates")
    masks.add_argument("--foreground-masks", type=Path,
                       help="Directory with <sha256>/OP-05/foreground.png or <sha256>/foreground.png")
    args = parser.parse_args()
    counts = run_batch(args.input, args.output, foreground_mask=args.foreground_mask, foreground_masks=args.foreground_masks)
    print(json.dumps(counts))
    return 1 if counts["dlq"] else 0


if __name__ == "__main__":
    sys.exit(main())

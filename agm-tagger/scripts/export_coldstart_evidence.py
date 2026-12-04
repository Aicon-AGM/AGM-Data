"""Create a review copy of a completed cloud batch without copying model weights or input photographs."""
import argparse
import hashlib
import json
import os
import tarfile
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import url2pathname

from agm_tagger.coldstart_io import read_json as load, validate_inputs
from agm_tagger.models.probes import L1OperatorOutput


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def put_json(archive, name, obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2).encode()
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, BytesIO(data))


def export(root, archive, section="all"):
    inputs = validate_inputs(load(root / "inputs.json"))
    put_json(archive, "inputs.json", inputs)
    archive.add(root / "ground/routes.json", "routes.json")
    folder_for = {4: "l1", 5: "l1", 6: "ground", 7: "features", 8: "features",
                  9: "features", 10: "features", 11: "l1", 12: "ocr"}
    artifacts = {}
    for row in inputs:
        number = row["number"]
        digest = row["asset_id"].removeprefix("sha256:")
        if sha(root / "input" / row["filename"]) != digest:
            raise ValueError(f"{number}: input bytes changed")
        dest = f"原始输出/{number}"
        if section != "probes":
            add_vlm(archive, root / "vlm" / digest, dest)
        if section == "vlm":
            continue
        cpu_dir = root / "cpu/records" / digest[:2] / digest
        cpu = load(cpu_dir / "result.json")
        cpu_files = load(cpu_dir / "checkpoint.json")
        if cpu["asset_id"] != row["asset_id"] or cpu_files["result.json"] != sha(cpu_dir / "result.json"):
            raise ValueError(f"{number}: CPU checkpoint disagrees with input or result")
        put_json(archive, dest + "/cpu-result.json", cpu)
        for index in range(1, 13):
            op = f"OP-{index:02}"
            if index > 3:
                work = root / folder_for[index] / digest / op
                report = load(work / "report.json")
                checks = load(work / "artifact_sha256.json")
            else:
                work = cpu_dir
                report = next((x for x in cpu.get("reports", []) if x["operator_id"] == op), None)
                if report is None:
                    reason = cpu.get("unavailable", {}).get(op, cpu.get("error"))
                    if not reason:
                        raise ValueError(f"missing {number} {op}")
                    put_json(archive, f"{dest}/{op}.json", {"status": "unavailable",
                             "message": reason, "partial": cpu.get("partial_diagnostics", {}).get(op)})
                    continue
                checks = cpu_files
            L1OperatorOutput.model_validate(report)
            if report["operator_id"] != op:
                raise ValueError(f"{number}: {op} folder holds {report['operator_id']}")
            put_json(archive, f"{dest}/{op}.json", report)
            for name, uri in report["artifact_uris"].items():
                path = Path(url2pathname(urlparse(uri).path)) if uri.startswith("file:") else work / uri
                path = path.resolve()
                if not path.is_relative_to(work.resolve()):
                    raise ValueError(f"unexpected artifact path: {path}")
                actual = sha(path)
                relative = path.relative_to(work).as_posix()
                if actual != checks[relative]:
                    raise ValueError(f"checksum mismatch: {path}")
                local = f"{dest}/{op}/{relative}"
                copied = path.suffix.lower() in {".webp", ".png", ".json"}
                if copied:
                    archive.add(path, local)
                artifacts[local] = {"operator": op, "artifact": name, "sha256": actual, "bytes": path.stat().st_size,
                                    "cloud": str(path), "copied": copied}
    if section != "vlm":
        put_json(archive, "云端产物索引.json", artifacts)


def add_vlm(archive, folder, dest):
    for required in ("content.json", "enum.json", "enum_flip.json", "receipt.json", "zoom.json", "review.json"):
        if not (folder / required).is_file():
            raise ValueError(f"{folder}: missing {required}")
    required_calls = [folder / name for name in ("content", "enum", "enum_flip")]
    for index, box in enumerate(load(folder / "zoom.json")["boxes"]):
        if not box.get("error"):
            required_calls.append(folder / "zoom" / f"box-{index:03d}")
    for call in required_calls:
        if not call.with_suffix(".receipt.json").is_file():
            raise ValueError(f"missing VLM invocation receipt: {call}")
    # Only structured calls and their receipts travel with the review copy.
    files = {folder / name for name in ("evidence.json", "zoom.json", "review.json", "receipt.json")}
    for receipt in folder.rglob("*.receipt.json"):
        answer = receipt.with_name(receipt.name.removesuffix(".receipt.json") + ".json")
        if not answer.is_file() or sha(answer) != load(receipt)["output_sha256"]:
            raise ValueError(f"VLM invocation receipt failed integrity check: {receipt}")
        files.update((receipt, answer))
    for file in sorted(files):
        if file.is_file():
            if not file.resolve().is_relative_to(folder.resolve()):
                raise ValueError(f"unexpected VLM evidence path: {file}")
            archive.add(file, f"{dest}/vlm-{file.relative_to(folder).as_posix()}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--section", choices=("all", "probes", "vlm"), default="all")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("choose a new output file")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "review.tgz"
        with tarfile.open(stage, mode="x:gz", dereference=True) as archive:
            export(args.root.resolve(), archive, args.section)
        os.link(stage, args.output)
    print(sha(args.output), args.output)


if __name__ == "__main__":
    main()

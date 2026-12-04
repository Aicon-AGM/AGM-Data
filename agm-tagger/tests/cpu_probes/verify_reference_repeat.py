"""Reproduce the 20-file repeatability check against an authorized local archive."""

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts"))
from run_cpu_probes import run_batch


def inventory(folder):
    index = {}
    for path in folder.glob("records/*/*/result.json"):
        record = json.loads(path.read_bytes())
        index[record["asset_id"]] = {
            "status": record["status"], "unavailable": record.get("unavailable", {}),
            "error": record.get("error"), "color_policy": record.get("color_policy"),
            "payloads": {r["operator_id"]: r["payload"] for r in record.get("reports", [])},
            "partial": {op: diag["measured"] for op, diag in record.get("partial_diagnostics", {}).items()},
            "overlays": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in path.parent.glob("*.webp")},
        }
    return index


def measure(archive_file, output):
    with tempfile.TemporaryDirectory() as work:
        base = Path(work)
        src = base / "images"
        src.mkdir()
        with zipfile.ZipFile(archive_file) as z:
            eligible = []
            for i in range(1, 151):
                name = f"{i:03d}.jpg"
                with z.open(name) as stream, Image.open(stream) as im:
                    if min(im.size) < 768 or im.width * im.height > 48_000_000:
                        continue
                (src / name).write_bytes(z.read(name))
                eligible.append(name)
                if len(eligible) == 20:
                    break
        if len(eligible) != 20:
            raise ValueError("20 eligible numbered images are required")
        first, second = base / "first", base / "second"
        counts = run_batch(src, first)
        assert run_batch(src, second) == counts
        assert (first / "config.json").read_bytes() == (second / "config.json").read_bytes()
        a, b = inventory(first), inventory(second)
        assert len(a) == len(b) == 20
        if a != b:
            raise AssertionError("the two observations differ for: " + ", ".join(k for k in a if a[k] != b[k]))
        summary = {
            "authorized_use": "internal evaluation", "selection": "first 20 numbered JPGs with min side >=768 and <=48MP",
            "counts": counts, "inputs": json.loads((first / "inputs.json").read_bytes()),
            "runtime": json.loads((first / "config.json").read_bytes()), "identical_observations": len(a),
            "exact_comparison": "per-operator numeric payloads, enums, abstention reasons and lossless overlay SHA-256; exclude elapsed_ms and output paths",
            "valid_reports": dict(Counter(op for row in a.values() for op in row["payloads"])),
            "op01_cct_null": sum(row["payloads"].get("OP-01", {}).get("cct_kelvin_est", "absent") is None for row in a.values()),
            "partial_diagnostics": dict(Counter(op for row in a.values() for op in row["partial"])),
            "unavailable_reasons": dict(Counter(op + ": " + why for row in a.values() for op, why in row["unavailable"].items())),
            "color_policies": dict(Counter(row["color_policy"] for row in a.values())),
            "overlay_count_per_run": sum(len(row["overlays"]) for row in a.values()),
            "first_receipt": json.loads((first / "receipt.json").read_bytes()),
            "second_receipt": json.loads((second / "receipt.json").read_bytes()),
        }
        with output.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, sort_keys=True, indent=2, ensure_ascii=False)
            stream.write("\n")
        print(counts, summary["valid_reports"], summary["unavailable_reasons"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.archive, args.output)

"""Batch manifest checks and write-once JSON shared by cold-start commands."""
import json
import os
import re
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validate_inputs(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("inputs.json must contain a nonempty array")
    numbers, names, assets = set(), set(), set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected an inputs.json record")
        number, name, asset = (row.get(k) for k in ("number", "filename", "asset_id"))
        if type(number) is not int or number < 0 or number in numbers:
            raise ValueError(f"invalid or duplicated input number: {number!r}")
        if (not isinstance(name, str) or not name.strip() or name in {".", ".."}
                or PureWindowsPath(name).name != name or name.casefold() in names):
            raise ValueError(f"invalid or duplicated input filename: {name!r}")
        if not isinstance(asset, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", asset) or asset in assets:
            raise ValueError(f"invalid or duplicated input asset_id: {asset!r}")
        numbers.add(number)
        names.add(name.casefold())
        assets.add(asset)
    return rows


def write_json_once(path, value):
    """Publish complete JSON atomically; an identical rerun reuses the original file."""
    path = Path(path)
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / "record.json"
            staged.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                              encoding="utf-8", newline="\n")
            try:
                os.link(staged, path)
                return
            except FileExistsError:
                if not path.is_file():
                    raise
    if read_json(path) != value:
        raise FileExistsError(f"refusing to overwrite different evidence: {path}; choose a fresh output")

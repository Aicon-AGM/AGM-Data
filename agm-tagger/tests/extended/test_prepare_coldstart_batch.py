import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def make_image(directory, name, color):
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)
    return path


def test_number_aliases_collision_and_byte_copies(tmp_path):
    source = tmp_path / "source"
    zero = make_image(source, "a/000.png", "red")
    make_image(source, "001.png", "blue")
    make_image(source, "b/1.png", "green")
    make_image(source, "b/silk.png", "white")
    (source / "z.png").write_bytes(zero.read_bytes())
    (source / "notes.md").write_text("ignored")
    manifests = []
    for name in ("one", "two"):
        target = tmp_path / name
        subprocess.run([sys.executable, str(SCRIPTS/"prepare_coldstart_batch.py"),
                        "--input", str(source), "--root", str(target)], check=True)
        rows = json.loads((target/"inputs.json").read_bytes())
        assert [r["number"] for r in rows] == [0, 2, 3, 4]
        assert rows[0]["source_names"] == ["a/000.png", "z.png"]
        for r in rows:
            data = (target/"input"/r["filename"]).read_bytes()
            assert r["asset_id"] == "sha256:"+hashlib.sha256(data).hexdigest()
            assert r["bytes"] == len(data)
            assert all((source/name).read_bytes() == data for name in r["source_names"])
        manifests.append(rows)
    assert manifests[0] == manifests[1]


def test_rejects_overlap_existing_target_and_failed_batch(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from prepare_coldstart_batch import prepare
    source = tmp_path / "photos"
    make_image(source, "a.png", "blue")
    with pytest.raises(ValueError, match="overlap"):
        prepare(source, source/"output")
    existing = tmp_path/"existing"
    existing.mkdir()
    (existing/"unchanged").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        prepare(source, existing)
    assert (existing/"unchanged").read_bytes() == b"keep"
    (source/"z.jpg").write_bytes(b"broken image")
    with pytest.raises(ValueError, match="invalid image"):
        prepare(source, tmp_path/"new")
    assert not (tmp_path/"new").exists()
    assert not list(tmp_path.glob(".prepare-coldstart-*"))

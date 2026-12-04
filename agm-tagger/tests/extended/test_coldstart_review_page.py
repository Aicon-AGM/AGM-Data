import hashlib
import importlib.util
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from PIL import Image
import pytest


path = Path(__file__).resolve().parents[2] / "scripts/render_coldstart_review.py"
spec = importlib.util.spec_from_file_location("render_coldstart_review", path)
page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(page)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []
        self.ids = set()

    def handle_starttag(self, tag, attributes):
        for key, value in attributes:
            if key in ("src", "href"):
                self.urls.append(value)
            elif key == "id":
                self.ids.add(value)


@pytest.mark.parametrize("numbers,original_dir", [([6], "原图"), ([2, 19], "input")])
def test_portable_page_binds_every_link_and_crop(tmp_path, numbers, original_dir):
    source = tmp_path / original_dir
    source.mkdir()
    rows = []
    for n in numbers:
        name = f"素材 {n} & fashion.png"
        original = source / name
        Image.new("RGB", (32, 38), (n, 50, 100)).save(original)
        rows.append(
            {
                "number": n,
                "filename": name,
                "asset_id": "sha256:"
                + hashlib.sha256(original.read_bytes()).hexdigest(),
                "zoom": {
                    "boxes": [
                        {
                            "box_id": f"{n}-01",
                            "expanded_crop_xyxy_px": [2, 3, 22, 28],
                            "visible": None,
                            "phrase": "布料",
                            "evidence_cn": "局部遮挡",
                            "conf": 0.41,
                        }
                    ]
                },
            }
        )
    (tmp_path / "结果汇总.json").write_text(
        json.dumps({"assets": list(reversed(rows))}), encoding="utf-8"
    )
    (tmp_path / "inputs.json").write_text(json.dumps(rows), encoding="utf-8")
    output = page.build(tmp_path)
    rendered = output.read_text("utf-8")
    assert rendered.count('class="enumgrid"') == len(numbers)
    assert rendered.count('class="ops"') == len(numbers)
    assert rendered.count("模型无法判定") == len(numbers)
    assert (
        "上一张" not in rendered
        if len(numbers) == 1
        else 'href="#img-2">← 上一张' in rendered
    )
    links = Links()
    links.feed(rendered)
    for address in links.urls:
        url = urlsplit(address)
        assert not url.scheme and not url.netloc
        if url.fragment:
            assert url.fragment in links.ids
        if url.path:
            target = (tmp_path / unquote(url.path)).resolve()
            assert target.is_relative_to(tmp_path) and target.is_file()
    for n in numbers:
        with Image.open(tmp_path / "局部复判预览" / str(n) / f"{n}-01.jpg") as cropped:
            assert cropped.size == (40, 50)
    source.joinpath(rows[0]["filename"]).write_bytes(b"changed after export")
    with pytest.raises(ValueError, match="哈希"):
        page.build(tmp_path)

"""Exercise the intake UI with an authorized local photo and a fresh temporary store."""
import argparse
import hashlib
import json
import os
import shutil
import socket
import tempfile
import threading
import time
from pathlib import Path
from urllib.request import url2pathname
from urllib.parse import urlsplit

import uvicorn
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from agm_tagger.main import create_app
from agm_tagger.storage import StorageConfig


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--channel", help="Installed Chrome or Edge channel, e.g. msedge")
    options = parser.parse_args()
    digest = sha(options.photo)
    with tempfile.TemporaryDirectory(prefix="agm-browser-") as tmp:
        root = Path(tmp)
        inbox = root / "imports"
        inbox.mkdir()
        source = inbox / ("internal-check" + options.photo.suffix)
        shutil.copyfile(options.photo, source)
        Image.new("RGB", (32, 32)).save(inbox / "small.png")
        app = create_app(StorageConfig(inbox, root / "state"))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 15
                while not server.started and time.monotonic() < deadline:
                    time.sleep(.05)
                if not server.started:
                    raise RuntimeError("Local server did not start")
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(channel=options.channel,
                                                        executable_path=os.getenv("AGM_BROWSER_EXE") or None)
                    page = browser.new_page(locale="zh-CN")
                    page.goto(f"http://127.0.0.1:{port}/")
                    page.locator("#paths").fill(source.name + "\nsmall.png")
                    page.locator("#shoot").fill("disposable-browser-check")
                    page.locator("#source").fill("internal_evaluation_copy")
                    submit = page.get_by_role("button", name="提交入库")
                    submit.click()
                    expect(page.locator("#ingestResult")).to_contain_text("新增 1 · 已存在 0 · 拒收 1")
                    page.get_by_role("button", name="sha256:" + digest).click()
                    page.get_by_text("展开完整 JSON").click()
                    record = json.loads(page.locator("#assetMeta pre").inner_text())
                    assert record["asset_id"] == "sha256:" + digest
                    assert all(record[key] is None for key in record if key.startswith("layer"))
                    copy = Path(url2pathname(urlsplit(record["media_meta"]["uri_original"]).path))
                    assert sha(copy) == sha(options.photo) == digest
                    submit.click()
                    expect(page.locator("#ingestResult")).to_contain_text("新增 0 · 已存在 1 · 拒收 1")
                    browser.close()
                    print(json.dumps({"intake_ui": "passed", "file": options.photo.name, "asset": record["asset_id"],
                                      "width": record["media_meta"]["width"], "height": record["media_meta"]["height"],
                                      "source_copy_hash_match": True, "duplicates_second_run": 1,
                                      "small_image_rejected": True, "unmeasured_layers": 4}, ensure_ascii=False))
            finally:
                server.should_exit = True
                thread.join(timeout=10)


if __name__ == "__main__":
    main()

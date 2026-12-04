import os
import socket
import threading
import time
from contextlib import closing

import uvicorn
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from agm_tagger.http_models import IngestRequest
from agm_tagger.main import create_app
from agm_tagger.storage import AssetStore, StorageConfig


def test_real_browser_and_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("AGM_SINGLE_WORKBENCH", "1")
    config = StorageConfig(tmp_path/"imports", tmp_path/"state")
    config.import_root.mkdir()
    Image.new("RGB", (1000, 800), (12,120,130)).save(config.import_root/"demo.jpg")
    store = AssetStore(config)
    req = IngestRequest.model_validate({"items":[{"source_uri":"demo.jpg","source_type":"internal","shoot_id":"s"}]})
    asset = store.ingest(req).accepted[0].asset_id
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        server = uvicorn.Server(uvicorn.Config(create_app(config),log_level="error",proxy_headers=False))
        thread = threading.Thread(target=server.run,kwargs={"sockets":[listener]},daemon=True)
        thread.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True, executable_path=os.getenv("AGM_CHROME_PATH"))
                page = browser.new_page()
                base = "http://127.0.0.1:"+str(listener.getsockname()[1])
                deadline=time.monotonic()+10
                while not server.started and time.monotonic()<deadline:
                    time.sleep(.05)
                page.goto(base)
                page.get_by_text("单图在线审片",exact=True).click()
                page.locator("#reviewer").fill("R1")
                page.locator("#claim").click()
                expect(page.locator("#edit")).to_be_enabled()
                expect(page.locator("#meta")).to_contain_text(asset)
                for _ in range(12):
                    page.locator("#plus").click()
                expect(page.locator("#level")).to_have_text("400%")
                page.locator("#hand_anatomy").select_option("U")
                page.locator("#content_grounding").select_option("1")
                page.reload()
                expect(page.locator("#content_grounding")).to_have_value("1")
                page.locator("#decision").select_option("REJECT")
                page.locator("#submit").click()
                expect(page.locator("#last")).to_contain_text("REJECTED")
                page.locator("#claim").click()
                expect(page.locator("#status")).to_contain_text("队列为空")
                browser.close()
            with closing(store.connect()) as db:
                assert db.execute("SELECT count(*) FROM single_reviews WHERE response_json IS NOT NULL").fetchone()[0]==1
        finally:
            server.should_exit=True
            thread.join(5)

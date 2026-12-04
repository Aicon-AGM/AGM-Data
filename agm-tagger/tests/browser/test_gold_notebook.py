"""Run with pytest tests/browser/test_gold_notebook.py in a Playwright Chromium environment."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from playwright.sync_api import expect, sync_playwright


NOTEBOOK = Path(__file__).resolve().parents[2] / "tools" / "gold-notebook.html"


@pytest.fixture
def browser():
    with sync_playwright() as playwright:
        executable = os.getenv("AGM_CHROME_PATH")
        kwargs = {"executable_path": executable} if executable else {}
        instance = playwright.chromium.launch(headless=True, **kwargs)
        yield instance
        instance.close()


def reviewer(page, code):
    page.locator("#reviewer").fill(code)
    page.locator("#switch").click()


def exported(page, destination):
    with page.expect_download() as download:
        page.locator("#download").click()
    download.value.save_as(destination)
    return json.loads(destination.read_text(encoding="utf-8"))


def test_two_reviews_evidence_and_transfer(browser, tmp_path):
    photo = tmp_path / "未见鞋.jpg"
    second = tmp_path / "another.png"
    Image.new("RGB", (1200, 800), "#764565").save(photo)
    Image.new("RGB", (800, 1200), "#808080").save(second)
    digest = "sha256:" + hashlib.sha256(photo.read_bytes()).hexdigest()
    expected = tmp_path / "export.json"
    page = browser.new_page(viewport={"width": 1420, "height": 960}, accept_downloads=True)
    network, failures = [], []
    page.on("request", lambda req: network.append(req.url) if req.url.startswith(("http://", "https://")) else None)
    page.on("pageerror", lambda err: failures.append(str(err)))
    page.goto(NOTEBOOK.as_uri())
    reviewer(page, "R01")
    page.locator("#photos").set_input_files([photo, second])
    expect(page.locator("#queue li")).to_have_count(2)
    assert page.locator("#hash").inner_text() == digest
    page.locator("#ready").click()
    assert "真实图像类别" in page.locator("#notice").inner_text()
    page.locator("#classes input[value=no_visible_shoes]").check()
    page.locator("#visible").fill("面部\n衣领")
    page.locator("#absent").fill("高跟鞋")
    page.locator("#motion").select_option("uncertain")
    page.locator("#dimension").select_option("hand_anatomy")
    page.locator("#score").select_option("U")
    page.locator("#route").select_option("HUMAN_REVIEW")
    page.locator("#rules input[value=C-08]").check()
    page.locator("#context").fill("候选同时添加了不可见的高跟鞋和手提包")
    page.locator("#ready").click()
    assert "证据框" in page.locator("#notice").inner_text()
    bounds = page.locator("#overlay").bounding_box()
    left, top, width, height = (bounds[k] for k in ("x", "y", "width", "height"))
    page.mouse.move(left + width * 0.18, top + height * 0.16)
    page.mouse.down()
    page.mouse.move(left + width * 0.77, top + height * 0.82)
    page.mouse.up()
    page.locator("#regions input").fill("取景止于胸口，画面仅可见面部和衣领。")
    page.locator("#ready").click()
    assert "已标为待复核" in page.locator("#notice").inner_text()
    reviewer(page, "R02")
    assert not page.locator("#visible").input_value()
    page.locator("#visible").fill("另一名审片人的独立判断")
    page.locator("#save").click()
    data = exported(page, expected)
    assert data["status"] == "PERSONAL_DRAFTS_ONLY"
    assert [e["reviewer_id"] for e in data["entries"]] == ["R01", "R02"]
    final, pending = data["entries"]
    assert final["asset_id"] == digest and final["entry_status"] == "READY_FOR_ADJUDICATION"
    assert final["evidence_regions"][0]["bbox_norm"] == pytest.approx([0.18, 0.16, 0.77, 0.82], abs=0.005)
    assert pending["entry_status"] == "IN_PROGRESS"
    page.reload()
    assert "恢复" in page.locator("#notice").inner_text()
    assert page.locator("#stage").is_hidden()
    page.close()

    fresh = browser.new_page()
    fresh.goto(NOTEBOOK.as_uri())
    reviewer(fresh, "R01")
    fresh.locator("#load-json").set_input_files(expected)
    expect(fresh.locator("#queue li")).to_have_count(1)
    expect(fresh.locator("#visible")).to_be_disabled()
    fresh.locator("#photos").set_input_files(photo)
    expect(fresh.locator("#visible")).to_be_enabled()
    assert fresh.locator("#visible").input_value() == "面部\n衣领"
    assert fresh.locator("#regions input").input_value().startswith("取景止于")
    data["entries"][0]["visible_entities"] = ["conflict"]
    expected.write_text(json.dumps(data), encoding="utf-8")
    fresh.locator("#load-json").set_input_files(expected)
    expect(fresh.locator("#notice")).to_contain_text("跳过冲突 1")
    assert fresh.locator("#visible").input_value() == "面部\n衣领"
    data["entries"][0]["evidence_regions"][0]["bbox_norm"] = [0.7, 0, 0.1, 1]
    expected.write_text(json.dumps(data), encoding="utf-8")
    fresh.locator("#load-json").set_input_files(expected)
    expect(fresh.locator("#notice")).to_contain_text("导入失败")
    assert "坐标" in fresh.locator("#notice").inner_text()
    assert fresh.locator("#visible").input_value() == "面部\n衣领"
    assert network == [] and failures == []
    fresh.close()


def test_multiple_tabs_preserve_independent_reviews(browser, tmp_path):
    img = tmp_path / "same.png"
    Image.new("RGB", (120, 300)).save(img)
    with browser.new_context(accept_downloads=True) as context:
        first, second, competing = (context.new_page() for _ in range(3))
        for page, who in [(first, "R01"), (second, "R02"), (competing, "R01")]:
            page.goto(NOTEBOOK.as_uri())
            reviewer(page, who)
            page.locator("#photos").set_input_files(img)
            expect(page.locator("#visible")).to_be_enabled()
            page.locator("#visible").fill(who + " existing view")
        first.locator("#save").click()
        expect(first.locator("#notice")).to_contain_text("草稿已保存")
        second.locator("#save").click()
        expect(second.locator("#notice")).to_contain_text("草稿已保存")
        competing.locator("#save").click()
        expect(competing.locator("#notice")).to_contain_text("另一标签页已更新")
        doc = exported(first, tmp_path / "all.json")
        assert {r["reviewer_id"] for r in doc["entries"]} == {"R01", "R02"}


def test_v1_migration_multidimension_zoom_and_conversion(browser, tmp_path):
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (1600, 1000), "#967963").save(photo)
    asset = "sha256:" + hashlib.sha256(photo.read_bytes()).hexdigest()
    old = {"asset_id": asset, "reviewer_id": "R1", "filename": photo.name, "width": 1600, "height": 1000,
           "entry_status": "READY_FOR_ADJUDICATION", "probe_classes": ["other"], "visible_entities": ["袖口"],
           "excluded_entities": [], "motion_context": "uncertain", "dimension": "hand_anatomy",
           "score": "U", "expected_route": "HUMAN_REVIEW", "expected_rules": ["C-05"], "candidate_context": "手部可见度低",
           "evidence_regions": [{"bbox_norm": [.25,.25,.5,.5], "description": "袖口遮挡手腕"}],
           "updated_at_utc": "2026-01-01T00:00:00Z"}
    export = {"schema_version":"agm.gold-draft.v1", "status":"PERSONAL_DRAFTS_ONLY", "entries":[old]}
    with browser.new_context(viewport={"width": 1440, "height": 950}, accept_downloads=True) as context:
        page = context.new_page()
        page.add_init_script("localStorage.setItem('agm.gold-notebook.v1', " + json.dumps(json.dumps(export)) + ")")
        page.goto(NOTEBOOK.as_uri())
        reviewer(page,"R1")
        page.locator("#photos").set_input_files(photo)
        expect(page.locator("#score")).to_have_value("U")
        page.locator("#dimension").select_option("style_fidelity")
        expect(page.locator("#score")).to_have_value("")
        page.locator("#score").select_option("2")
        page.locator("#route").select_option("NO_CONFLICT_EXPECTED")
        # zoom with real wheel input and check CSS against native pixels
        view = page.locator("#viewport").bounding_box()
        cx,cy=view["x"]+view["width"]/2,view["y"]+view["height"]/2
        page.mouse.move(cx,cy)
        for _ in range(16):
            page.mouse.wheel(0,-100)
        expect(page.locator("#zoom-label")).to_have_text("400%")
        rect = page.locator("#overlay").bounding_box()
        assert abs(rect["width"] - 6400) < 1
        page.mouse.move(cx-45,cy-20)
        page.mouse.down()
        page.mouse.move(cx+45,cy+20)
        page.mouse.up()
        page.locator("#regions input").fill("光线渐变平滑")
        page.locator("#zoom-fit").click()
        expect(page.locator("#zoom-label")).to_contain_text("适配")
        page.locator("#ready").click()
        expect(page.locator("#dimensions-summary button")).to_have_count(2)
        page.locator("#dimensions-summary button",has_text="手部解剖").click()
        expect(page.locator("#context")).to_have_value(old["candidate_context"])
        export_path = tmp_path/"v2.json"
        result = exported(page, export_path)
    assert result["schema_version"] == "agm.gold-draft.v2"
    hand,style=result["entries"]
    assert hand==old and style["dimension"]=="style_fidelity" and style["score"]=="2"
    assert style["evidence_regions"][0]["bbox_norm"] == pytest.approx([(cx-45-rect["x"])/6400,
           (cy-20-rect["y"])/4000,(cx+45-rect["x"])/6400,(cy+20-rect["y"])/4000],abs=.001)
    out=tmp_path/"verdict"
    command=[sys.executable,str(NOTEBOOK.parents[1]/"scripts/convert_gold_verdict.py"),str(export_path),
             "--asset-id",asset,"--reviewer","R1","--decision","REJECT","--output",str(out)]
    subprocess.run(command,check=True)
    verdict=json.loads((out/"verdict.json").read_bytes())
    assert verdict["dimension_scores"]=={"hand_anatomy":"U","style_fidelity":"2"} and verdict["decision"]=="REJECT"
    assert json.loads((out/"evidence.json").read_bytes())["entries"]==result["entries"]
    result["entries"].append({**hand,"score":"1"})
    export_path.write_text(json.dumps(result),"utf-8")
    command[-1]=str(tmp_path/"conflict")
    failed=subprocess.run(command,capture_output=True,text=True)
    assert failed.returncode and "conflicting drafts" in failed.stderr and not Path(command[-1]).exists()

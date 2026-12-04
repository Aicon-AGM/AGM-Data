from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from agm_tagger.main import create_app
from agm_tagger.storage import StorageConfig


def site(config, peer="127.0.0.1"):
    return TestClient(create_app(config), client=(peer, 12000))


def claim(http, reviewer):
    return http.get("/v2/workbench/next-task", params={"reviewer_id": reviewer})


def test_single_claim_media_submit_retry_restart_and_expiry(tmp_path, monkeypatch):
    monkeypatch.setenv("AGM_SINGLE_WORKBENCH","1")
    folder = tmp_path / "imports"
    folder.mkdir()
    config = StorageConfig(folder, tmp_path / "data")
    with site(config) as r1, site(config) as r2:
        for i in range(2):
            name = f"{i}.png"
            Image.new("RGB", (800, 800), (100, i, 122)).save(folder / name)
            r1.post("/v2/assets/ingest", json={"items":[{"source_uri":name,"source_type":"internal","shoot_id":"t"}]}).raise_for_status()
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(claim,http,who) for http,who in [(r1,"A"),(r2,"B")]]
            a,b = [f.result().json() for f in futures]
        assert a["payload"]["asset_id"] != b["payload"]["asset_id"]
        assert claim(r1,"A").json()["task_id"] == a["task_id"]
        assert claim(r2,"A").status_code == 409
        assert r2.get(a["payload"]["image_url"]).status_code == 409
        raw = r1.get(a["payload"]["image_url"])
        assert raw.status_code == 200 and raw.headers["content-type"] == "image/png"
        assert raw.content in [(folder/name).read_bytes() for name in ("0.png","1.png")]
        assert r1.get("/v2/workbench/next-task?reviewer_id=C").status_code == 204
        assert r1.get("/v2/workbench/next-task?reviewer_id=A&mode=look").status_code == 503
        request = {"task_id":a["task_id"],"reviewer_id":"A","mode":"single","idempotency_key":"my-key","elapsed_ms":12,
                   "verdict":{"asset_id":a["payload"]["asset_id"],"dimension_scores":{"hand_anatomy":"U","style_fidelity":"2"},
                              "corrections":[{"field":"x","value":"corrected","bbox_norm":[0,0,1,1]}],"decision":"ACCEPT"}}
        def submit(client, obj):
            return client.post("/v2/workbench/submit-verdict",json=obj)
        assert submit(r2,request).status_code == 409
        original = submit(r1,request)
        assert original.json()["new_asset_status"] == "EXPERT_LOCKED"
        assert submit(r1,{**request,"elapsed_ms":14}).status_code == 409
        assert r1.get(a["payload"]["image_url"]).status_code == 409
        cookie = r1.cookies["agm_single_session"]
        with closing(r1.app.state.assets.connect()) as db, db:
            db.execute("UPDATE single_reviews SET expires=0 WHERE task=?", (b["task_id"],))
        reclaim = claim(r1,"A").json()
        assert reclaim["payload"]["asset_id"] == b["payload"]["asset_id"] and reclaim["task_id"] != b["task_id"]
        assert r2.get(b["payload"]["image_url"]).status_code == 409
        newer = {**request,"task_id":reclaim["task_id"],"verdict":{**request["verdict"],"asset_id":b["payload"]["asset_id"]}}
        assert submit(r1,newer).status_code == 409
        assert submit(r1,{**newer,"idempotency_key":"second"}).status_code == 200
    with site(config) as restarted:
        restarted.cookies.set("agm_single_session",cookie,path="/v2/workbench")
        assert submit(restarted,request).json()==original.json()
        assert claim(restarted,"A").status_code==204
        asset = restarted.get("/v2/assets/"+a["payload"]["asset_id"]+"?include_signed_urls=false")
        assert asset.json()["record"]["status"]=="EXPERT_LOCKED"
        assert restarted.get("/single-workbench",headers={"Sec-Fetch-Site":"cross-site"}).status_code==403
    with site(config, "8.8.8.8") as remote:
        assert remote.get("/single-workbench").status_code==403


def test_full_size_tiff_view_is_same_origin_png(tmp_path, monkeypatch):
    monkeypatch.setenv("AGM_SINGLE_WORKBENCH", "1")
    folder=tmp_path/"imports"
    folder.mkdir()
    original=folder/"demo.tif"
    Image.new("RGB",(1081,800),(15,25,45)).save(original)
    data=original.read_bytes()
    config=StorageConfig(folder,tmp_path/"out")
    with site(config) as http:
        http.post("/v2/assets/ingest",json={"items":[{"source_uri":original.name,"source_type":"internal","shoot_id":"s"}]}).raise_for_status()
        view=http.get(claim(http,"T").json()["payload"]["image_url"])
        assert view.headers["content-type"]=="image/png"
        with Image.open(BytesIO(view.content)) as decoded:
            assert decoded.size==(1081,800) and decoded.getpixel((100,100))==(15,25,45)
    assert original.read_bytes()==data


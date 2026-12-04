"""SQLite-backed single-image review leases on previously ingested assets."""

import hashlib
import io
import json
import shutil
import tempfile
import time
from contextlib import closing
from datetime import datetime, timezone
from urllib.parse import urlencode
from uuid import uuid4

from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image, ImageCms, ImageOps
from starlette.background import BackgroundTask

from . import http_models as wire
from .storage import FORMATS, ServiceError


def conflict(message):
    return ServiceError(409, "ERR_TASK_LOCK_CONFLICT", message)


def session_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def browser_tiff(stream, headers):
    # Chromium lacks TIFF decoding. Preserve the full displayed geometry; ICC
    # normalization applies only to this display copy, never to stored bytes.
    with Image.open(stream) as source:
        oriented = ImageOps.exif_transpose(source)
        if icc := oriented.info.get("icc_profile"):
            alpha = oriented.getchannel("A") if "A" in oriented.getbands() else None
            if alpha is not None:
                oriented = oriented.convert("RGB")
            try:
                oriented = ImageCms.profileToProfile(oriented, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                                      ImageCms.createProfile("sRGB"), outputMode="RGB")
            except (ValueError, OSError, ImageCms.PyCMSError) as err:
                raise ServiceError(422, "ERR_INVALID_IMAGE", "TIFF 的 ICC 配置无法转换为 sRGB。") from err
            if alpha is not None:
                oriented.putalpha(alpha)
        else:
            oriented = oriented.convert("RGBA" if "A" in oriented.getbands() else "RGB")
        encoded = tempfile.SpooledTemporaryFile(max_size=4*1024*1024)
        try:
            oriented.save(encoded, "PNG")
            encoded.seek(0)
        except BaseException:
            encoded.close()
            raise
    return StreamingResponse(iter(lambda: encoded.read(1024*1024), b""), media_type="image/png",
                             headers=headers, background=BackgroundTask(encoded.close))


class SingleWorkbench:
    def __init__(self, assets):
        self.assets = assets
        with closing(assets.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS single_reviews (
                task TEXT PRIMARY KEY, asset TEXT NOT NULL REFERENCES imports(asset_id),
                reviewer TEXT NOT NULL, session TEXT NOT NULL, expires REAL NOT NULL,
                request_key TEXT, request_json TEXT, response_json TEXT,
                UNIQUE(reviewer, request_key))""")
            db.execute("CREATE INDEX IF NOT EXISTS single_reviews_asset ON single_reviews(asset, expires)")
            db.execute("CREATE INDEX IF NOT EXISTS single_reviews_reviewer ON single_reviews(reviewer, expires)")

    def claim(self, reviewer, token, lease_sec):
        with closing(self.assets.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            row = db.execute("""SELECT task, asset, expires, session FROM single_reviews
                                WHERE reviewer=? AND request_key IS NULL AND expires>?""", (reviewer, now)).fetchone()
            owner = session_hash(token)
            if row:
                task, asset, expires, saved_owner = row
                if owner != saved_owner:
                    raise conflict("该审片人在另一浏览器有有效租约。")
            else:
                pick = db.execute("""SELECT i.asset_id FROM imports i
                    WHERE COALESCE(json_extract(i.record_json,'$.status'),'INGESTED') IN ('INGESTED','NEEDS_EXPERT_REVIEW')
                    AND NOT EXISTS (SELECT 1 FROM single_reviews r WHERE r.asset=i.asset_id
                        AND (r.request_key IS NOT NULL OR r.expires>?)) ORDER BY i.rowid LIMIT 1""", (now,)).fetchone()
                if not pick:
                    return None
                asset, task, expires = pick[0], uuid4().hex, now + lease_sec
                db.execute("INSERT INTO single_reviews(task,asset,reviewer,session,expires) VALUES(?,?,?,?,?)",
                           (task, asset, reviewer, owner, expires))
            query = urlencode({"reviewer_id": reviewer})
            return wire.TaskResponse(task_id=task, mode="single", lease_expires_at=datetime.fromtimestamp(expires, timezone.utc),
                                     payload={"asset_id": asset, "image_url": f"/v2/workbench/single-media/{task}?{query}"})

    def submit(self, req, token):
        request_json = json.dumps(req.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        with closing(self.assets.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT asset,reviewer,session,expires,request_json,response_json
                                FROM single_reviews WHERE task=?""", (req.task_id,)).fetchone()
            if not row or row[1] != req.reviewer_id or row[2] != session_hash(token) or row[0] != req.verdict.asset_id:
                raise conflict("任务、图片、审片人或登录浏览器与租约不匹配。")
            if row[4] is not None:
                if request_json == row[4]:
                    return wire.VerdictResponse.model_validate_json(row[5])
                raise conflict("任务已提交，重试须使用完全相同的提交内容和幂等键。")
            if row[3] <= time.time():
                raise conflict("租约已过期，请重新领图。")
            used = db.execute("SELECT 1 FROM single_reviews WHERE reviewer=? AND request_key=?",
                              (req.reviewer_id, req.idempotency_key)).fetchone()
            if used:
                raise conflict("此幂等键已用于另一任务。")
            status = "EXPERT_LOCKED" if req.verdict.decision == "ACCEPT" else "REJECTED"
            updated = db.execute("""UPDATE imports SET record_json=json_set(record_json,'$.status',?)
                WHERE asset_id=? AND COALESCE(json_extract(record_json,'$.status'),'INGESTED')
                IN ('INGESTED','NEEDS_EXPERT_REVIEW')""", (status, row[0])).rowcount
            if updated != 1:
                raise conflict("资产状态已更改，请复核。")
            response = wire.VerdictResponse(task_id=req.task_id, new_asset_status=status, next_action="CONTINUE", qa_snapshot={})
            db.execute("UPDATE single_reviews SET request_key=?,request_json=?,response_json=? WHERE task=?",
                       (req.idempotency_key, request_json, response.model_dump_json(), req.task_id))
            return response

    def media(self, task, reviewer, token):
        with closing(self.assets.connect()) as db:
            row = db.execute("""SELECT i.raw_key FROM imports i JOIN single_reviews r ON r.asset=i.asset_id
                                WHERE r.task=? AND r.reviewer=? AND r.session=? AND r.expires>?
                                AND r.request_key IS NULL""", (task, reviewer, session_hash(token), time.time())).fetchone()
        if not row:
            raise conflict("原图需要当前浏览器的有效租约。")
        key = row[0]
        mime = {ext: content for ext, content in FORMATS.values()}.get(key.rsplit(".",1)[-1])
        if not mime:
            raise ServiceError(422, "ERR_INVALID_IMAGE", "无法识别资产原图格式。")
        headers = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
        if self.assets.objects:
            objects = self.assets.objects
            body = objects.internal.get_object(Bucket=objects.bucket, Key=key)["Body"]
            if mime == "image/tiff":
                with closing(body), tempfile.TemporaryFile() as stream:
                    shutil.copyfileobj(body, stream)
                    stream.seek(0)
                    return browser_tiff(stream, headers)
            def chunks():
                with closing(body):
                    yield from body.iter_chunks(1024*1024)
            return StreamingResponse(chunks(), media_type=mime, headers=headers, background=BackgroundTask(body.close))
        path = (self.assets.data_root / key).resolve()
        if not path.is_relative_to(self.assets.data_root / "raw") or not path.is_file():
            raise ServiceError(404, "ERR_NOT_FOUND", "找不到该资产的原图副本。")
        if mime == "image/tiff":
            return browser_tiff(path, headers)
        return FileResponse(path, media_type=mime, headers=headers)

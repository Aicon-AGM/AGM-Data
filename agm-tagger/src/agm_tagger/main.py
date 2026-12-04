"""AGM internal contract gateway. Start with uvicorn agm_tagger.main:app."""

import logging
import os
import secrets
from ipaddress import ip_address, ip_network
import sys
from contextlib import asynccontextmanager, closing
from importlib.resources import files
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, Query, Request, Response, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.exceptions import HTTPException
from starlette.websockets import WebSocketDisconnect

from . import http_models as wire
from .models import AssetId, LookSpecCardV2, LookSpecInput
from .profiles import ModelRoles
from .single_workbench import SingleWorkbench
from .storage import AssetStore, ServiceError, StorageConfig

LOG = logging.getLogger(__name__)


def error_response(request: Request, status: int, code: str, message: str, details=None):
    body = wire.APIError(error_code=code, message=message, request_id=request.state.request_id, details=details or {})
    return JSONResponse(status_code=status, content=body.model_dump(), headers={"X-Request-ID": body.request_id})


def create_app(config: StorageConfig | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.model_roles = ModelRoles.load_config()
        application.state.assets = AssetStore(config or StorageConfig.from_env())
        application.state.single_workbench = SingleWorkbench(application.state.assets) if os.getenv("AGM_SINGLE_WORKBENCH")=="1" else None
        yield

    responses = {code: {"model": wire.APIError} for code in (403, 404, 409, 422, 500, 503)}
    application = FastAPI(title="AGM Visual Tagger", version="2.0.0", lifespan=lifespan, responses=responses,
                          description="M1 摄入、去重与查询。未注册的下游服务以 HTTP 503 响应。")
    # Each operation is a synchronous backend callable. No workflow is acknowledged until
    # a registered implementation has persisted its job, lease or human decision.
    application.state.operations = {}
    application.state.workbench_events = None

    @application.middleware("http")
    async def identify_request(request: Request, call_next):
        request.state.request_id = f"req_{uuid4().hex}"
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        violations = [{"field": list(e["loc"]), "type": e["type"], "message": e["msg"]} for e in exc.errors()]
        code = "ERR_SCHEMA_VALIDATION"
        if request.url.path == "/v2/looks/compile-spec-card":
            for v in violations:
                if v["field"] == ["body", "asset_ids"] and v["type"] == "too_short":
                    code = "ERR_INSUFFICIENT_LOOK_REFS"
        return error_response(request, 422, code, "Request failed contract validation.", {"violations": violations})

    @application.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError):
        return error_response(request, exc.status, exc.code, str(exc), exc.details)

    @application.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return error_response(request, exc.status_code, "ERR_NOT_FOUND" if exc.status_code == 404 else "ERR_HTTP",
                              str(exc.detail))

    @application.exception_handler(ClientError)
    @application.exception_handler(BotoCoreError)
    async def storage_error(request: Request, exc: Exception):
        LOG.error("Object storage failure, request=%s exception=%s", request.state.request_id, type(exc).__name__)
        return error_response(request, 503, "ERR_SERVICE_UNAVAILABLE", "Object storage unavailable.",
                              {"service": "object_storage"})

    @application.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        LOG.exception("Request failed, request=%s", request.state.request_id)
        return error_response(request, 500, "ERR_INTERNAL", "Request failed. Inspect the server log by request ID.")

    def invoke(name, *args):
        handler = application.state.operations.get(name)
        if handler is None:
            raise ServiceError(503, "ERR_SERVICE_UNAVAILABLE", "Required service has not been connected.", service=name)
        return handler(*args)

    def internal_workbench(request):
        if not application.state.single_workbench:
            raise ServiceError(503, "ERR_SERVICE_UNAVAILABLE", "单图审片服务未启用。")
        try:
            peer = ip_address(request.client.host)
            internal = peer.is_loopback or any(peer in net for net in map(ip_network, (
                "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")))
        except (AttributeError, ValueError):
            internal = False
        fetch_site = request.headers.get("sec-fetch-site")
        if not internal or fetch_site not in (None, "same-origin", "none"):
            raise ServiceError(403, "ERR_HTTP", "单图审片仅支持内网同源访问。")
        return application.state.single_workbench

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        html = files("agm_tagger").joinpath("web", "index.html").read_text(encoding="utf-8")
        link = '<a href="/single-workbench">单图在线审片</a>' if application.state.single_workbench else ''
        return html.replace("<!--single-workbench-->", link)

    @application.get("/single-workbench", response_class=HTMLResponse, include_in_schema=False)
    def single_page(request: Request):
        internal_workbench(request)
        return files("agm_tagger").joinpath("web", "single.html").read_text(encoding="utf-8")

    @application.get("/v2/workbench/single-media/{task_id}", include_in_schema=False)
    def single_media(task_id: str, reviewer_id: str, request: Request):
        backend = internal_workbench(request)
        return backend.media(task_id, reviewer_id, request.cookies.get("agm_single_session", ""))

    @application.get("/gold-notebook", response_class=HTMLResponse, include_in_schema=False)
    def gold_notebook():
        page = Path(__file__).resolve().parents[2] / "tools/gold-notebook.html"
        if not page.is_file():
            page = Path(sys.prefix, "share", "agm-tagger", "gold-notebook.html")
        return page.read_text(encoding="utf-8")

    @application.get("/healthz", include_in_schema=False)
    def health():
        with closing(application.state.assets.connect()) as db:
            db.execute("SELECT 1").fetchone()
        roles = application.state.model_roles
        return {"status": "ok", "milestone": "M1", "storage": "s3" if application.state.assets.objects else "local",
                "model_roles": {"cold_start": roles.cold_start.model_id, "student_base": roles.distillation.student_base,
                                "student_checkpoint": roles.distillation.checkpoint}}

    @application.post("/v2/assets/ingest", response_model=wire.IngestResponse, status_code=202)
    def ingest(payload: wire.IngestRequest):
        return application.state.assets.ingest(payload)

    @application.get("/v2/assets/{asset_id}", response_model=wire.AssetResponse)
    def get_asset(asset_id: AssetId, include_signed_urls: bool = True):
        return application.state.assets.get(asset_id, include_signed_urls)

    @application.post("/v2/tagger/run-l1-l2", response_model=wire.RunResponse, status_code=202)
    def run_l1_l2(payload: wire.RunRequest):
        return invoke("tagger", payload)

    @application.get("/v2/workbench/next-task", response_model=wire.TaskResponse, responses={204: {"description": "Queue empty"}})
    def next_task(request: Request, response: Response, reviewer_id: Annotated[str, Query(min_length=1)], mode: wire.ReviewMode = "single",
                  lease_sec: Annotated[int, Query(ge=1, le=86400)] = 900):
        if mode == "single" and application.state.single_workbench:
            backend = internal_workbench(request)
            token = request.cookies.get("agm_single_session") or secrets.token_urlsafe(32)
            result = backend.claim(reviewer_id, token, lease_sec)
            if result is None:
                return Response(status_code=204, headers={"Cache-Control":"no-store"})
            response.set_cookie("agm_single_session", token, httponly=True, samesite="strict",
                                secure=request.url.scheme == "https", path="/v2/workbench", max_age=86400)
            response.headers["Cache-Control"] = "no-store"
            return result
        result = invoke("next_task", reviewer_id, mode, lease_sec)
        return result if result is not None else Response(status_code=204)

    @application.post("/v2/workbench/submit-verdict", response_model=wire.VerdictResponse)
    def submit_verdict(payload: wire.VerdictRequest, request: Request):
        if payload.mode == "single" and application.state.single_workbench:
            backend = internal_workbench(request)
            return backend.submit(payload, request.cookies.get("agm_single_session", ""))
        return invoke("submit_verdict", payload)

    @application.post("/v2/looks/compile-spec-card", response_model=LookSpecCardV2, status_code=201)
    def compile_look(payload: LookSpecInput):
        return invoke("compile_look", payload)

    @application.get("/v2/workbench/qa-metrics", response_model=wire.QAResponse)
    def qa_metrics(window_hours: Annotated[int, Query(ge=1)] = 168,
                   reviewer_id: Annotated[str | None, Query(min_length=1)] = None):
        return invoke("qa_metrics", window_hours, reviewer_id)

    @application.post("/v2/datasets/compile-snapshot", response_model=wire.SnapshotResponse, status_code=202)
    def compile_snapshot(payload: wire.SnapshotRequest):
        return invoke("compile_snapshot", payload)

    @application.get("/v2/jobs/{job_id}", response_model=wire.JobResponse)
    def get_job(job_id: str):
        return invoke("jobs", job_id)

    @application.websocket("/v2/ws/workbench")
    async def workbench_events(socket: WebSocket, reviewer_id: Annotated[str, Query(min_length=1)]):
        await socket.accept()
        feed = application.state.workbench_events
        if feed is None:
            await socket.close(code=1013, reason="workbench service unavailable")
            return
        try:
            async for event in feed(reviewer_id):
                await socket.send_json(wire.WorkbenchEvent.model_validate(event).model_dump(mode="json"))
        except WebSocketDisconnect:
            return

    return application


app = create_app()

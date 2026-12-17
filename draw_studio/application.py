"""ColabReel ASGI application. Run python app.py to serve the built web client."""
from __future__ import annotations

import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, SecretStr
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles

from . import __version__, release_version
from .api import events, generation, library, llm, proxies, purge, workflows
from .api.core import COOKIE, HttpBoundary, LoginAttempts, State, media_file, readable
from .api.error_models import ErrorEnvelope
from .api.errors import problem_response
from .api.responses import AgentEvent, Health, Ok, StudioSseEvent
from .errors import LlmError, StateConflict
from .proxy import ProxyNotFound
from .runtime import Runtime, open_runtime
from .workflows.harness_errors import HarnessError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Password(BaseModel):
    model_config = ConfigDict(extra="forbid")

    password: SecretStr


class Assets(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if response.status_code in {200, 206, 304} and re.search(r"-[\w-]{8,}\.\w+$", path):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


def create_app(*, root: Path | None = None, dist: Path | None = None, services: Runtime | None = None) -> FastAPI:
    data = root or (services.root if services else Path(os.environ.get("QP_ROOT", PROJECT_ROOT)))
    web = dist or PROJECT_ROOT / "web" / "dist"
    attempts = LoginAttempts()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with open_runtime(data, services) as runtime:
            app.state.runtime = runtime
            yield

    app = FastAPI(
        title="ColabReel",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.add_middleware(HttpBoundary)

    @app.exception_handler(HarnessError)
    async def harness_error(request: Request, exc: HarnessError):
        return problem_response(exc, request=request)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return problem_response(exc, request=request)

    @app.exception_handler(ResponseValidationError)
    async def invalid_response(request: Request, exc: ResponseValidationError):
        return problem_response(exc, request=request)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        return problem_response(exc, request=request)

    @app.exception_handler(LlmError)
    async def provider_error(request: Request, exc: LlmError):
        return problem_response(exc, request=request)

    @app.exception_handler(ProxyNotFound)
    async def proxy_missing(request: Request, exc: ProxyNotFound):
        return problem_response(exc, request=request)

    @app.exception_handler(ValueError)
    async def invalid_value(request: Request, exc: ValueError):
        return problem_response(exc, request=request)

    @app.exception_handler(StateConflict)
    async def conflict(request: Request, exc: StateConflict):
        return problem_response(exc, request=request)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        return problem_response(exc, request=request)

    @readable(app, "/healthz")
    def health(s: State) -> Health:
        active = s.workflows.active_summary()
        running = bool(active and active["status"] == "running")
        snap = s.studio.snapshot()
        active_turns = bool(s.harness_sessions.active_keys())
        releasing = bool(snap.get("releasing_endpoints"))
        return {
            "ok": True,
            "backend": "colab",
            "version": release_version(),
            "build_id": os.getenv("QP_BUILD_ID") or None,
            "workflow_running": running,
            "queue_len": len(snap["queue"]),
            "busy": bool(
                snap["current"]
                or snap["queue"]
                or running
                or snap["phase"] in {"starting", "stopping"}
                or releasing
                or active_turns
            ),
        }

    @readable(app, "/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @readable(app, "/", include_in_schema=False)
    def index(request: Request):
        path = web / "index.html"
        if not path.is_file():
            raise HTTPException(503, "前端尚未构建，请在 web 目录运行 npm ci 和 npm run build")
        return media_file(request, path, "text/html")

    def check_password(request: Request, password: str, secret: dict[str, str]):
        # Uvicorn resolves forwarded client addresses only for trusted proxy peers.
        ip = request.client.host if request.client else "local"
        attempts.check(ip, password, secret["password"])

    def cookie(response: JSONResponse, value: str, age: int):
        response.set_cookie(COOKIE, value, max_age=age, path="/", secure=True, httponly=True, samesite="lax")
        return response

    @app.post("/api/login", response_model=Ok)
    def login(body: Password, request: Request, s: State):
        check_password(request, body.password.get_secret_value(), s.secret)
        return cookie(JSONResponse({"ok": True}), s.secret["token"], 2592000)

    @app.post("/api/logout", response_model=Ok)
    def logout():
        return cookie(JSONResponse({"ok": True}), "", 0)

    for module in (events, generation, llm, proxies, library, workflows, purge):
        app.include_router(module.router)
    app.mount("/assets", Assets(directory=web / "assets", check_dir=False), name="assets")
    default_schema = app.openapi

    def openapi():
        if app.openapi_schema is not None:
            return app.openapi_schema
        schema = default_schema()
        components = schema.setdefault("components", {})
        schemas = components.setdefault("schemas", {})
        # Request validation errors are serialized by invalid_request() above as HTTP 400 ErrorEnvelope.
        for unused in ("HTTPValidationError", "ValidationError"):
            schemas.pop(unused, None)
        components["securitySchemes"] = {
            "cookie": {"type": "apiKey", "in": "cookie", "name": COOKIE},
            "bearer": {"type": "http", "scheme": "bearer"},
        }
        err_schema = ErrorEnvelope.model_json_schema(ref_template="#/components/schemas/{model}")
        for def_name, def_schema in err_schema.pop("$defs", {}).items():
            schemas[def_name] = def_schema
        schemas["ErrorEnvelope"] = err_schema
        event_schema = AgentEvent.model_json_schema(ref_template="#/components/schemas/{model}")
        for def_name, def_schema in event_schema.pop("$defs", {}).items():
            schemas[def_name] = def_schema
        schemas["AgentEvent"] = event_schema
        sse_schema = StudioSseEvent.model_json_schema(ref_template="#/components/schemas/{model}")
        for def_name, def_schema in sse_schema.pop("$defs", {}).items():
            schemas[def_name] = def_schema
        schemas["StudioSseEvent"] = sse_schema

        error_ref = {
            "description": "统一错误响应",
            "content": {
                "application/json": {"schema": {"$ref": "#/components/schemas/ErrorEnvelope"}},
            },
        }
        for path, methods in schema["paths"].items():
            for method, op in methods.items():
                responses = op.setdefault("responses", {})
                if "422" in responses:
                    del responses["422"]
                    responses["400"] = error_ref
                if path.startswith("/api/"):
                    responses["default"] = error_ref
                    if path != "/api/login":
                        op["security"] = [{"cookie": []}, {"bearer": []}]
        app.openapi_schema = schema
        return schema

    app.openapi = openapi
    return app

"""
chatgpt-sub/relay — релей для ChatGPT/Codex (Railway / HuggingFace Space / VPS).

Зачем: auth.openai.com и chatgpt.com/backend-api недоступны из РФ, а VPN не нужен.
Релей живёт на зарубежном IP и отдаёт результат клиенту.

Маршруты:
    GET  /health          -> 200 "ok"
    GET  /limits          -> последние пойманные заголовки лимитов Codex (JSON)
    *    /backend/<rest>  -> https://chatgpt.com/backend-api/<rest>
    *    /<rest>          -> https://auth.openai.com/<rest>   (в т.ч. страницы входа)

ВАЖНО: страницы логина OpenAI — это SPA, которая строит маршрут из адресной строки.
Поэтому auth-часть проксируется в КОРЕНЬ релея (страница /codex/device, /log-in),
а не под /auth/... — иначе SPA падает с "No result found for routeId".

Пробрасывается метод, query-string, тело (JSON / form-urlencoded / любые байты)
и все заголовки клиента, кроме hop-by-hop и content-length (их выставляет httpx),
плюс все пользовательские (Authorization, chatgpt-account-id, originator,
OpenAI-Beta, Content-Type, session_id ...).

SSE отдаётся потоком: httpx.AsyncClient.stream(...) + StreamingResponse,
без чтения тела в память. content-length / content-encoding / transfer-encoding
upstream не копируются. Заголовки и токены не логируются.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import time
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("openai-relay")

AUTH_UPSTREAM = os.getenv("AUTH_UPSTREAM", "https://auth.openai.com")
BACKEND_UPSTREAM = os.getenv("BACKEND_UPSTREAM", "https://chatgpt.com/backend-api")

REQUEST_DROP = frozenset(
    {
        "host",
        "connection",
        "content-length",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "upgrade",
        "expect",
        "x-forwarded-for",
        "x-forwarded-proto",
        "x-forwarded-host",
        "forwarded",
        "accept-encoding",
    }
)

RESPONSE_DROP = frozenset(
    {
        "content-length",
        "content-encoding",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "upgrade",
    }
)

CORS_HEADERS = {
    "access-control-allow-origin": "*",
    "access-control-allow-methods": "GET,POST,PUT,PATCH,DELETE,OPTIONS,HEAD",
    "access-control-allow-headers": "*",
    "access-control-max-age": "86400",
}

TIMEOUT = httpx.Timeout(connect=20.0, read=600.0, write=600.0, pool=30.0)
METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]

LIMIT_HEADER = re.compile(r"^(x-codex-|x-ratelimit-|x-rate-limit-)", re.IGNORECASE)

LIMITS: dict[str, object] = {"at": None, "headers": {}}
LIMITS_TTL_SECONDS = 3600


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.client = httpx.AsyncClient(
        timeout=TIMEOUT,
        follow_redirects=False,
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=16),
    )
    log.info("relay started: auth=%s backend=%s", AUTH_UPSTREAM, BACKEND_UPSTREAM)
    try:
        yield
    finally:
        await app.state.client.aclose()
        log.info("relay stopped")


app = FastAPI(title="openai-codex-relay", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
@app.middleware("http")
async def strip_auth_prefix(request: Request, call_next):
    """Сайт OpenAI иногда ведёт на /auth/<page> (легаси-путь). На нашем домене
    такого префикса нет, поэтому /auth/... перенаправляем в корень."""
    path = request.url.path
    if path == "/auth" or path.startswith("/auth/"):
        target = path[5:] or "/"
        if request.url.query:
            target = f"{target}?{request.url.query}"
        return RedirectResponse(url=target, status_code=307)
    return await call_next(request)



@app.get("/health")
@app.get("/healthz")
async def health() -> PlainTextResponse:
    return PlainTextResponse("ok\n", headers={"cache-control": "no-store"})


@app.get("/limits")
async def limits() -> JSONResponse:
    fresh = LIMITS.get("at") is not None and (time.time() - float(LIMITS["at"])) < LIMITS_TTL_SECONDS  # type: ignore[arg-type]
    payload = LIMITS if fresh else {"at": None, "headers": {}, "note": "no Codex response captured yet"}
    return JSONResponse(payload, headers={"cache-control": "no-store"})


def _rewrite_location(items: list[tuple[str, str]], origin: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for key, value in items:
        if key.lower() == "location":
            if value.startswith(BACKEND_UPSTREAM):
                value = f"{origin}/backend{value[len(BACKEND_UPSTREAM):]}"
            elif value.startswith(AUTH_UPSTREAM):
                value = f"{origin}{value[len(AUTH_UPSTREAM):]}"
        out.append((key, value))
    return out


def _strip_cookie_domain(value: str) -> str:
    return ";".join(part for part in value.split(";") if not part.strip().lower().startswith("domain="))


def _response_headers(upstream: httpx.Response) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for key, value in upstream.headers.multi_items():
        lowered = key.lower()
        if lowered in RESPONSE_DROP:
            continue
        if lowered == "set-cookie":
            value = _strip_cookie_domain(value)
        items.append((key, value))
    present = {key.lower() for key, _ in items}
    for key, value in CORS_HEADERS.items():
        if key not in present:
            items.append((key, value))
    items.append(("cache-control", "no-store"))
    return items


async def _proxy(request: Request, prefix: str) -> Response:
    if request.method == "OPTIONS" and "access-control-request-method" in request.headers:
        return Response(status_code=204, headers=dict(CORS_HEADERS))

    upstream_base = BACKEND_UPSTREAM if prefix == "backend" else AUTH_UPSTREAM
    rest = request.path_params.get("rest") or ""
    target = f"{upstream_base}/{rest}" if rest else f"{upstream_base}/"
    if request.url.query:
        target = f"{target}?{request.url.query}"

    body = await request.body()
    headers = [(key, value) for key, value in request.headers.items() if key.lower() not in REQUEST_DROP]
    headers.append(("accept-encoding", "identity"))

    client: httpx.AsyncClient = request.app.state.client
    content = body if request.method not in ("GET", "HEAD") and body else None

    try:
        upstream_request = client.build_request(request.method, target, headers=headers, content=content)
        upstream = await client.send(upstream_request, stream=True)
    except httpx.HTTPError as exc:
        log.warning("upstream unreachable: %s", type(exc).__name__)
        return JSONResponse(
            {"error": "upstream_unreachable", "detail": type(exc).__name__},
            status_code=502,
            headers=dict(CORS_HEADERS),
        )

    if prefix == "backend":
        captured = {
            key.lower(): value for key, value in upstream.headers.multi_items() if LIMIT_HEADER.match(key)
        }
        if captured:
            LIMITS["at"] = time.time()
            LIMITS["headers"] = captured

    items = _rewrite_location(_response_headers(upstream), str(request.base_url).rstrip("/"))
    raw = [(key.encode("latin-1"), value.encode("latin-1")) for key, value in items]

    if request.method == "HEAD" or upstream.status_code in (204, 205, 304):
        await upstream.aclose()
        response = Response(status_code=upstream.status_code)
        response.raw_headers = raw
        return response

    encoding = (upstream.headers.get("content-encoding") or "identity").lower().strip()
    chunk_iter: AsyncIterator[bytes] = upstream.aiter_bytes() if encoding not in ("", "identity") else upstream.aiter_raw()

    async def body_stream() -> AsyncIterator[bytes]:
        try:
            async for chunk in chunk_iter:
                yield chunk
        finally:
            await upstream.aclose()

    response = StreamingResponse(body_stream(), status_code=upstream.status_code)
    response.raw_headers = raw
    return response


@app.api_route("/backend", methods=METHODS)
@app.api_route("/backend/{rest:path}", methods=METHODS)
async def backend_proxy(request: Request) -> Response:
    return await _proxy(request, "backend")


@app.api_route("/", methods=METHODS)
@app.api_route("/{rest:path}", methods=METHODS)
async def auth_proxy(request: Request) -> Response:
    return await _proxy(request, "auth")

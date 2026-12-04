#!/usr/bin/env python3
"""flow-mcp API gateway — final, session-scoped project management.

Design:
- Exactly ONE project is created (or opened) per server run.
  On the first generation request, the gateway ensures a project is
  active; from then on that project is cached for the lifetime of the
  process. Subsequent requests never create another project.
  If the user manually closes the project in the Flow window, the
  gateway re-opens the SAME project — it never creates a second one.
- SafeFastAPI bypasses FastAPI >=0.142's native telemetry middleware
  (fixes the `get_logger() takes 1 positional argument` 500).
- MCP SDK 2.x compatible: read_timeout_seconds is a float, not timedelta.
- No ORJSON dependency (Pydantic serializer is faster).
- flow_status is TTL-cached; dashboard and /credits don't block on the
  single MCP session lock during a long generation.
- Uploads run off the event loop; downloads stream with immutable
  cache headers; GZip compresses JSON/HTML/text.
- Diagnostics: /dashboard/tools, /dashboard/projects, /healthz.
"""
import os, json, time, uuid, secrets, asyncio, mimetypes, logging
from pathlib import Path
from contextlib import asynccontextmanager, AsyncExitStack
from string import Template
from urllib.parse import quote

# ─── FastAPI telemetry bypass ─────────────────────────────────────────────
from fastapi import FastAPI

class SafeFastAPI(FastAPI):
    """FastAPI subclass that skips the native telemetry ASGI wrapper."""
    async def __call__(self, scope, receive, send):
        scope["app"] = self
        stack = self.middleware_stack
        if stack is None:
            try:
                stack = self.build_middleware_stack()
                self.middleware_stack = stack
            except Exception:
                stack = None
        if stack is None:
            await self.router(scope, receive, send)
        else:
            await stack(scope, receive, send)

# ─── remaining imports ───────────────────────────────────────────────────
from fastapi import Request, HTTPException, UploadFile, File, Depends
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import (
    PlainTextResponse, FileResponse, RedirectResponse, HTMLResponse, JSONResponse,
)
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import uvicorn

log = logging.getLogger("flow-gateway")

# ─── config ──────────────────────────────────────────────────────────────
FLOW_MCP_DIR = os.environ["FLOW_MCP_DIR"]
FLOW_MCP_HOME = Path(os.environ.get("FLOW_MCP_HOME", str(Path.home() / ".flow-mcp")))
OUTPUT_ROOT = Path(os.environ.get("FLOW_MCP_OUTPUT", str(Path.home() / "flow-mcp-out")))
_OUTPUT_ROOT_RESOLVED = OUTPUT_ROOT.resolve()
UPLOAD_DIR = OUTPUT_ROOT / "_uploads"
PORT = int(os.environ.get("GATEWAY_PORT", "8000"))
DASH_USER = os.environ.get("DASHBOARD_USER", "admin")
DASH_PASS = os.environ.get("DASHBOARD_PASSWORD") or os.environ.get("PROFILE_ENC_PASSWORD", "")

STATUS_CACHE_TTL = float(os.environ.get("STATUS_CACHE_TTL", "5"))
GENERATE_TIMEOUT = float(os.environ.get("GENERATE_TIMEOUT", "900"))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))
MCP_TOOL_TIMEOUT = float(os.environ.get("MCP_TOOL_TIMEOUT", "180"))
MCP_QUICK_TIMEOUT = float(os.environ.get("MCP_QUICK_TIMEOUT", "30"))
AUTO_CREATE_PROJECT = os.environ.get("FLOW_PROJECT_AUTOCREATE", "1") == "1"
DEFAULT_PROJECT = os.environ.get("FLOW_DEFAULT_PROJECT", "api")

STATE_FILE = FLOW_MCP_HOME / "gateway-state.json"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ─── state ───────────────────────────────────────────────────────────────
def load_state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {"prefix": secrets.token_urlsafe(9), "show_models": True, "refs": {}}

def save_state(s):
    STATE_FILE.write_text(json.dumps(s))

STATE = load_state()
save_state(STATE)

SESSION: ClientSession | None = None
LOCK = asyncio.Lock()
PROJECT_LOCK = asyncio.Lock()
TOOLS_CACHE: dict | None = None

# Session-scoped project state — one project per server run.
_SESSION_PROJECT_NAME: str | None = None
_SESSION_PROJECT_READY: bool = False
_SESSION_CREATE_USED: bool = False

# ─── TTL cache ───────────────────────────────────────────────────────────
class TTLCache:
    def __init__(self, ttl: float):
        self.ttl = ttl
        self._data: dict = {}
        self._lock = asyncio.Lock()

    async def get(self, key):
        async with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            ts, value = item
            if time.monotonic() - ts > self.ttl:
                del self._data[key]
                return None
            return value

    async def set(self, key, value):
        async with self._lock:
            self._data[key] = (time.monotonic(), value)

    async def invalidate(self, key=None):
        async with self._lock:
            if key is None:
                self._data.clear()
            else:
                self._data.pop(key, None)

STATUS_CACHE = TTLCache(STATUS_CACHE_TTL)

# ─── lifespan ────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app):
    global SESSION, _SESSION_PROJECT_NAME, _SESSION_PROJECT_READY, _SESSION_CREATE_USED
    _SESSION_PROJECT_NAME = None
    _SESSION_PROJECT_READY = False
    _SESSION_CREATE_USED = False
    stack = AsyncExitStack()
    params = StdioServerParameters(
        command="node",
        args=[str(Path(FLOW_MCP_DIR) / "dist" / "index.js")],
        env={**os.environ},
        cwd=FLOW_MCP_DIR,
    )
    r, w = await stack.enter_async_context(stdio_client(params))
    sess = await stack.enter_async_context(ClientSession(r, w))
    await sess.initialize()
    SESSION = sess
    try:
        yield
    finally:
        SESSION = None
        await stack.aclose()

# ─── app ─────────────────────────────────────────────────────────────────
app = SafeFastAPI(
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.add_middleware(GZipMiddleware, minimum_size=1024)
security = HTTPBasic()

# ─── MCP helpers ─────────────────────────────────────────────────────────
def _text(res):
    return "\n".join(c.text for c in res.content if getattr(c, "type", None) == "text")

async def call(name, args, timeout: float | None = None):
    if SESSION is None:
        raise HTTPException(503, "engine not ready")
    async with LOCK:
        res = await SESSION.call_tool(
            name, args,
            read_timeout_seconds=timeout if timeout is not None else MCP_TOOL_TIMEOUT,
        )
    if getattr(res, "isError", False):
        raise HTTPException(502, _text(res) or "engine error")
    t = _text(res)
    try:
        return json.loads(t)
    except Exception:
        return {"raw": t}

async def get_status(detailed: bool):
    key = ("status", bool(detailed))
    cached = await STATUS_CACHE.get(key)
    if cached is not None:
        return cached
    s = await call("flow_status", {"detailed": detailed})
    await STATUS_CACHE.set(key, s)
    return s

async def _list_tools_meta(force: bool = False) -> dict:
    global TOOLS_CACHE
    if TOOLS_CACHE is not None and not force:
        return TOOLS_CACHE
    if SESSION is None:
        return {}
    try:
        async with LOCK:
            async with asyncio.timeout(MCP_QUICK_TIMEOUT):
                res = await SESSION.list_tools()
        tools_list = getattr(res, "tools", None) or []
        TOOLS_CACHE = {
            (getattr(t, "name", None) or getattr(t, "toolName", None) or str(t)): t
            for t in tools_list
        }
    except Exception as e:
        log.warning("flow-gateway: list_tools failed: %s", e)
        TOOLS_CACHE = {}
    return TOOLS_CACHE

# ─── session-scoped project management ───────────────────────────────────
OPEN_TOOL_NAMES = (
    "flow_open_project", "flow_use_project", "flow_select_project",
    "flow_open", "flow_switch_project",
)
CREATE_TOOL_NAMES = (
    "flow_create_project", "flow_new_project", "flow_create",
)
LIST_TOOL_NAMES = (
    "flow_projects", "flow_list_projects", "flow_list",
)
PROJECT_ARG_VARIANTS = (
    {"project": None},
    {"name": None},
    {"projectName": None},
    {"title": None},
)

async def _verify_in_project(retries: int = 3, delay: float = 1.0) -> dict | None:
    """Poll flow_status until inProject, or give up."""
    for i in range(retries):
        s = await call("flow_status", {"detailed": True}, timeout=MCP_QUICK_TIMEOUT)
        await STATUS_CACHE.set(("status", True), s)
        if (s.get("flow") or {}).get("inProject"):
            return s
        if i < retries - 1:
            await asyncio.sleep(delay)
    return None

async def _try_open_project(name: str) -> dict | None:
    tools = await _list_tools_meta()
    for tool_name in OPEN_TOOL_NAMES:
        if tool_name not in tools:
            continue
        for template in PROJECT_ARG_VARIANTS:
            args = {k: (name if v is None else v) for k, v in template.items()}
            try:
                log.info("flow-gateway: opening project via %s(%s)", tool_name, args)
                await call(tool_name, args, timeout=MCP_QUICK_TIMEOUT)
                s = await _verify_in_project()
                if s:
                    return s
            except HTTPException as e:
                log.info("flow-gateway: %s failed: %s", tool_name, e.detail)
                continue
    return None

async def _try_create_project(name: str) -> dict | None:
    tools = await _list_tools_meta()
    for tool_name in CREATE_TOOL_NAMES:
        if tool_name not in tools:
            continue
        for template in PROJECT_ARG_VARIANTS:
            args = {k: (name if v is None else v) for k, v in template.items()}
            try:
                log.info("flow-gateway: creating project via %s(%s)", tool_name, args)
                await call(tool_name, args, timeout=MCP_QUICK_TIMEOUT)
                s = await _verify_in_project()
                if s:
                    return s
            except HTTPException as e:
                log.info("flow-gateway: %s failed: %s", tool_name, e.detail)
                continue
    return None

async def ensure_project(project_name: str) -> dict:
    """Ensure a project is active. At most ONE project is created per
    server run; the resulting project is cached for the process lifetime.
    """
    global _SESSION_PROJECT_NAME, _SESSION_PROJECT_READY, _SESSION_CREATE_USED

    async with PROJECT_LOCK:
        # Fast path: ready and still in project
        if _SESSION_PROJECT_READY:
            s = await call("flow_status", {"detailed": True}, timeout=MCP_QUICK_TIMEOUT)
            await STATUS_CACHE.set(("status", True), s)
            flow = s.get("flow") or {}
            if flow.get("inProject"):
                if project_name and project_name != _SESSION_PROJECT_NAME:
                    log.info(
                        "flow-gateway: body project='%s' ignored; using session project '%s'",
                        project_name, _SESSION_PROJECT_NAME,
                    )
                return s
            # Project closed externally — re-open the SAME project, never create a new one.
            log.info(
                "flow-gateway: project '%s' closed externally; re-opening (no new create)",
                _SESSION_PROJECT_NAME,
            )
            reopened = await _try_open_project(_SESSION_PROJECT_NAME)
            if reopened:
                return reopened
            raise HTTPException(
                503,
                f"session project '{_SESSION_PROJECT_NAME}' is no longer openable, "
                "and the gateway will not create a second project in this server run. "
                "Restart the gateway to start a fresh session project.",
            )

        # First call this server run
        _SESSION_PROJECT_NAME = project_name or DEFAULT_PROJECT
        s = await call("flow_status", {"detailed": True}, timeout=MCP_QUICK_TIMEOUT)
        await STATUS_CACHE.set(("status", True), s)
        flow = s.get("flow") or {}

        if not flow.get("signedIn"):
            raise HTTPException(
                503,
                f"flow is not signed in. Open {flow.get('url') or 'flow.google.com'} "
                "in the Flow Chrome window and sign in, then retry.",
            )

        if flow.get("inProject"):
            _SESSION_PROJECT_READY = True
            log.info(
                "flow-gateway: already in a project; locking it in as session project for this run"
            )
            return s

        opened = await _try_open_project(_SESSION_PROJECT_NAME)
        if opened:
            _SESSION_PROJECT_READY = True
            log.info(
                "flow-gateway: session project '%s' ready (opened)", _SESSION_PROJECT_NAME
            )
            return opened

        if AUTO_CREATE_PROJECT and not _SESSION_CREATE_USED:
            _SESSION_CREATE_USED = True  # one create attempt max per server run
            created = await _try_create_project(_SESSION_PROJECT_NAME)
            if created:
                _SESSION_PROJECT_READY = True
                log.info(
                    "flow-gateway: session project '%s' ready (created once this run)",
                    _SESSION_PROJECT_NAME,
                )
                return created

        tools = await _list_tools_meta()
        raise HTTPException(
            503,
            "engine is signed in but no project could be opened or created. "
            f"Requested session project: '{_SESSION_PROJECT_NAME}'. "
            f"Available MCP tools: {sorted(tools.keys()) or '(none visible)'}. "
            "Open or create a project manually in the Flow Chrome window, or set "
            "FLOW_DEFAULT_PROJECT to an existing project.",
        )

# ─── URL / auth helpers ──────────────────────────────────────────────────
def base_url(req: Request):
    proto = req.headers.get("x-forwarded-proto", req.url.scheme)
    host = req.headers.get("x-forwarded-host", req.headers.get("host", req.url.netloc))
    return f"{proto}://{host}"

def api_base(req: Request):
    return f"{base_url(req)}/{STATE['prefix']}"

def check_prefix(prefix: str):
    if prefix != STATE["prefix"]:
        raise HTTPException(404, "not found")

def file_url(req, path):
    try:
        rel = Path(path).resolve().relative_to(_OUTPUT_ROOT_RESOLVED)
    except Exception:
        return None
    return f"{api_base(req)}/files/{quote(str(rel))}"

def auth(cred: HTTPBasicCredentials = Depends(security)):
    ok = (
        secrets.compare_digest(cred.username, DASH_USER)
        and secrets.compare_digest(cred.password, DASH_PASS)
    )
    if not ok:
        raise HTTPException(401, "unauthorized", headers={"WWW-Authenticate": "Basic"})
    return cred

# ─── models text ─────────────────────────────────────────────────────────
MODELS_TEXT = """Models & credit cost (video spends credits; images are free, daily quota):
- Omni 1.2 Flash (default video): 3-15 s. 720p = 3 credits/s up to 10 s, 6/s after (10 s=30, 15 s=60). 360p ~ 1/3 of that.
- Veo 3.1 (Fast/Quality/Lite): fixed 8 s clips. (Fast/Quality leaving Flow Dec 5.)
- Images: Nano Banana 2.1 / Pro / Imagen = 0 credits (daily image quota).
Always pass max_credits to cap video spend; the scene is skipped if Flow quotes more."""

# ─── endpoints ───────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return RedirectResponse("/dashboard", 303)

@app.get("/healthz")
async def healthz():
    info = {
        "ok": SESSION is not None,
        "engine": "ready" if SESSION is not None else "not_ready",
        "auth_user": DASH_USER,
        "auth_pass_set": bool(DASH_PASS),
        "mcp_tool_timeout_seconds": MCP_TOOL_TIMEOUT,
        "auto_create_project": AUTO_CREATE_PROJECT,
        "default_project": DEFAULT_PROJECT,
        "session_project": _SESSION_PROJECT_NAME,
        "session_project_ready": _SESSION_PROJECT_READY,
        "session_create_used": _SESSION_CREATE_USED,
    }
    if SESSION is not None:
        try:
            s = await get_status(detailed=False)
            info["flow"] = s.get("flow", {})
        except Exception as e:
            info["flow_error"] = str(e)
    return info

@app.get("/{prefix}/llms.txt")
async def llms(prefix: str, req: Request):
    check_prefix(prefix)
    b = api_base(req)
    lines = [
        f"# flow-mcp API (base: {b})", "",
        "Endpoints (all under the current secret base above):",
        f"  POST {b}/generate/image   JSON {{prompt, aspect_ratio?, model?, reference_ids?[]}}",
        f"  POST {b}/generate/video   JSON {{prompt, aspect_ratio?, duration?, resolution?, model?, max_credits?, first_frame_id?, reference_ids?[]}}",
        f"  POST {b}/upload/reference multipart file -> {{id}}",
        f"  GET  {b}/credits          remaining credits / plan",
        f"  GET  {b}/files/<rel>      download a generated file", "",
        "The gateway manages a single project for the whole server run: it "
        "opens (or creates once) the session project on the first generation "
        "and reuses it thereafter. Restart the gateway to start a new one.", "",
    ]
    if STATE["show_models"]:
        lines += [MODELS_TEXT, ""]
    return PlainTextResponse(
        "\n".join(lines), headers={"Cache-Control": "private, max-age=30"}
    )

@app.get("/{prefix}/credits")
async def credits(prefix: str):
    check_prefix(prefix)
    s = await get_status(detailed=True)
    flow = s.get("flow", {})
    return {"flow": flow, "credits_remaining": flow.get("credits")}

@app.post("/{prefix}/upload/reference")
async def upload(prefix: str, file: UploadFile = File(...)):
    check_prefix(prefix)
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"file too large (max {MAX_UPLOAD_BYTES} bytes)")
    ext = Path(file.filename or "ref.png").suffix or ".png"
    rid = uuid.uuid4().hex[:12]
    dest = UPLOAD_DIR / f"{rid}{ext}"
    await asyncio.to_thread(dest.write_bytes, data)
    STATE["refs"][rid] = str(dest)
    save_state(STATE)
    return {"id": rid, "filename": file.filename, "bytes": len(data)}

def resolve_refs(ids):
    if not ids:
        return []
    out, missing = [], []
    for i in ids:
        if i in STATE["refs"]:
            out.append(STATE["refs"][i])
        else:
            missing.append(i)
    if missing:
        raise HTTPException(400, f"unknown reference_ids: {missing}")
    return out

async def generate(req: Request, scene: dict, project: str):
    await ensure_project(project)  # session-scoped: at most one project per run
    gen = await call("flow_generate", {"project": project, "scenes": [scene]})
    ids = [j["id"] for j in gen.get("jobs", [])]
    if not ids:
        raise HTTPException(502, f"engine returned no jobs: {gen}")

    last: dict = {}
    deadline = time.monotonic() + GENERATE_TIMEOUT
    consecutive_errors = 0
    while time.monotonic() < deadline:
        try:
            last = await call("flow_wait", {"job_ids": ids, "timeout_seconds": 40})
            consecutive_errors = 0
        except HTTPException:
            consecutive_errors += 1
            if consecutive_errors >= 3:
                raise
            await asyncio.sleep(1.5)
            continue
        if last.get("finished"):
            break

    files = [f for j in last.get("jobs", []) for f in j.get("files", [])]
    s = await call("flow_status", {"detailed": True})
    await STATUS_CACHE.set(("status", True), s)
    flow = s.get("flow", {})
    return {
        "ok": True,
        "finished": last.get("finished", False),
        "jobs": last.get("jobs", []),
        "files": [u for u in (file_url(req, f) for f in files) if u],
        "credits_remaining": flow.get("credits"),
        "flow": flow,
        "session_project": _SESSION_PROJECT_NAME,
    }

@app.post("/{prefix}/generate/image")
async def gen_image(prefix: str, req: Request, body: dict):
    check_prefix(prefix)
    if not body.get("prompt"):
        raise HTTPException(400, "missing 'prompt'")
    scene = {"prompt": body["prompt"], "type": "image"}
    for k in ("aspect_ratio", "model"):
        if body.get(k):
            scene[k] = body[k]
    if body.get("reference_ids"):
        scene["reference_images"] = resolve_refs(body["reference_ids"])
    return await generate(req, scene, body.get("project") or DEFAULT_PROJECT)

@app.post("/{prefix}/generate/video")
async def gen_video(prefix: str, req: Request, body: dict):
    check_prefix(prefix)
    if not body.get("prompt"):
        raise HTTPException(400, "missing 'prompt'")
    scene = {
        "prompt": body["prompt"],
        "type": "video",
        "max_credits": int(body.get("max_credits", 25)),
    }
    for k in ("aspect_ratio", "duration", "resolution", "model"):
        if body.get(k):
            scene[k] = body[k]
    ff = body.get("first_frame_id")
    if ff:
        if ff not in STATE["refs"]:
            raise HTTPException(400, f"unknown first_frame_id: {ff}")
        scene["first_frame"] = STATE["refs"][ff]
    if body.get("reference_ids"):
        scene["reference_images"] = resolve_refs(body["reference_ids"])
    return await generate(req, scene, body.get("project") or DEFAULT_PROJECT)

@app.get("/{prefix}/files/{rel:path}")
async def files(prefix: str, rel: str):
    check_prefix(prefix)
    p = (OUTPUT_ROOT / rel).resolve()
    try:
        p.relative_to(_OUTPUT_ROOT_RESOLVED)
    except ValueError:
        raise HTTPException(404, "not found")
    if not p.is_file():
        raise HTTPException(404, "not found")
    media = mimetypes.guess_type(p)[0] or "application/octet-stream"
    return FileResponse(
        p, media_type=media,
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )

# ─── dashboard ───────────────────────────────────────────────────────────
DASH = Template("""<!doctype html><html><head><meta charset=utf-8><title>flow-mcp gateway</title>
<style>body{font-family:system-ui;background:#0b0f14;color:#e6edf3;margin:0;padding:24px}
.card{background:#11161d;border:1px solid #232a33;border-radius:12px;padding:16px;margin:0 0 16px;max-width:860px}
h1{font-size:20px}code{background:#0b0f14;padding:2px 6px;border-radius:6px;word-break:break-all}
button{background:#238636;color:#fff;border:0;border-radius:8px;padding:8px 14px;cursor:pointer;margin-right:8px}
button.alt{background:#1f6feb}small{color:#8b949e}</style></head><body>
<h1>flow-mcp API gateway</h1>
<div class=card><b>Public base</b><br><code>$base</code><br><br>
<b>API base (secret path)</b><br><code>$api</code><br><br>
<b>llms.txt</b><br><code>$llms</code><br><br>
<b>Dashboard</b><br><code>$base/dashboard</code></div>
<div class=card><form method=post action=/dashboard/reset style=display:inline>
<button>Reset secret path</button></form>
<form method=post action=/dashboard/toggle style=display:inline>
<button class=alt>Toggle models/credits in llms.txt (now: $show)</button></form>
<br><small>Diagnostics: <a href="/dashboard/status">/dashboard/status</a>,
<a href="/dashboard/tools">/dashboard/tools</a>,
<a href="/dashboard/projects">/dashboard/projects</a></small></div>
<div class=card><b>Engine status</b><pre id=status>loading…</pre></div>
<script>fetch('/dashboard/status').then(r=>r.json()).then(j=>{document.getElementById('status').textContent=JSON.stringify(j,null,2)}).catch(e=>{document.getElementById('status').textContent='error: '+e})</script>
</body></html>""")

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(req: Request, _=Depends(auth)):
    b = base_url(req)
    return HTMLResponse(DASH.substitute(
        base=b,
        api=f"{b}/{STATE['prefix']}",
        llms=f"{b}/{STATE['prefix']}/llms.txt",
        show="ON" if STATE["show_models"] else "OFF",
    ))

@app.post("/dashboard/reset")
async def reset(_=Depends(auth)):
    STATE["prefix"] = secrets.token_urlsafe(9)
    save_state(STATE)
    await STATUS_CACHE.invalidate()
    return RedirectResponse("/dashboard", 303)

@app.post("/dashboard/toggle")
async def toggle(_=Depends(auth)):
    STATE["show_models"] = not STATE["show_models"]
    save_state(STATE)
    return RedirectResponse("/dashboard", 303)

@app.get("/dashboard/status")
async def dash_status(_=Depends(auth)):
    try:
        s = await get_status(detailed=False)
        flow = s.get("flow", {})
    except Exception as e:
        flow = {"error": str(e)}
    return {
        "prefix": STATE["prefix"],
        "show_models": STATE["show_models"],
        "flow": flow,
        "cached_for_seconds": STATUS_CACHE_TTL,
        "auto_create_project": AUTO_CREATE_PROJECT,
        "default_project": DEFAULT_PROJECT,
        "session_project": _SESSION_PROJECT_NAME,
        "session_project_ready": _SESSION_PROJECT_READY,
        "session_create_used": _SESSION_CREATE_USED,
    }

@app.get("/dashboard/tools")
async def dash_tools(_=Depends(auth)):
    if SESSION is None:
        raise HTTPException(503, "engine not ready")
    tools = await _list_tools_meta(force=True)
    return {
        "count": len(tools),
        "names": sorted(tools.keys()),
        "tools": [
            {
                "name": name,
                "description": getattr(t, "description", "") or "",
                "schema": getattr(t, "inputSchema", None) or getattr(t, "input_schema", None),
            }
            for name, t in sorted(tools.items())
        ],
    }

@app.get("/dashboard/projects")
async def dash_projects(_=Depends(auth)):
    if SESSION is None:
        raise HTTPException(503, "engine not ready")
    tools = await _list_tools_meta()
    for name in LIST_TOOL_NAMES:
        if name in tools:
            try:
                result = await call(name, {}, timeout=MCP_QUICK_TIMEOUT)
                return {"tool": name, "result": result}
            except HTTPException as e:
                return {"tool": name, "error": e.detail}
    raise HTTPException(
        404,
        "no project-listing tool found. Available: " + ", ".join(sorted(tools.keys())),
    )

# ─── run ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    kw = {"log_level": "info"}
    try:
        import uvloop  # noqa: F401
        kw["loop"] = "uvloop"
    except ImportError:
        pass
    try:
        import httptools  # noqa: F401
        kw["http"] = "httptools"
    except ImportError:
        pass
    uvicorn.run(app, host="127.0.0.1", port=PORT, **kw)

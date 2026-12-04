#!/usr/bin/env python3
"""flow-mcp API gateway: secret resettable path, dashboard, dynamic llms.txt, credits per generate."""
import os, json, time, uuid, secrets, asyncio, mimetypes
from pathlib import Path
from datetime import timedelta
from contextlib import asynccontextmanager, AsyncExitStack
from string import Template
from urllib.parse import quote

from fastapi import FastAPI, Request, HTTPException, UploadFile, File, Depends
from fastapi.responses import PlainTextResponse, FileResponse, RedirectResponse, JSONResponse, HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import uvicorn

FLOW_MCP_DIR = os.environ["FLOW_MCP_DIR"]
FLOW_MCP_HOME = Path(os.environ.get("FLOW_MCP_HOME", str(Path.home() / ".flow-mcp")))
OUTPUT_ROOT = Path(os.environ.get("FLOW_MCP_OUTPUT", str(Path.home() / "flow-mcp-out")))
UPLOAD_DIR = OUTPUT_ROOT / "_uploads"
PUBLIC_HOSTNAME = os.environ.get("PUBLIC_HOSTNAME", "localhost")
PORT = int(os.environ.get("GATEWAY_PORT", "8000"))
DASH_USER = os.environ.get("DASHBOARD_USER", "admin")
DASH_PASS = os.environ.get("DASHBOARD_PASSWORD") or os.environ.get("PROFILE_ENC_PASSWORD", "")
STATE_FILE = FLOW_MCP_HOME / "gateway-state.json"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True); UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

def load_state():
    if STATE_FILE.exists():
        try: return json.loads(STATE_FILE.read_text())
        except Exception: pass
    return {"prefix": secrets.token_urlsafe(9), "show_models": True, "refs": {}}
def save_state(s): STATE_FILE.write_text(json.dumps(s))
STATE = load_state(); save_state(STATE)

SESSION = None; LOCK = asyncio.Lock()

@asynccontextmanager
async def lifespan(app):
    global SESSION
    stack = AsyncExitStack()
    params = StdioServerParameters(command="node", args=[str(Path(FLOW_MCP_DIR)/"dist"/"index.js")],
                                   env={**os.environ}, cwd=FLOW_MCP_DIR)
    r, w = await stack.enter_async_context(stdio_client(params))
    sess = await stack.enter_async_context(ClientSession(r, w))
    await sess.initialize(); SESSION = sess
    try: yield
    finally: await stack.aclose()

# ---------------------------------------------------------------------------
# 🔧 رفع خطای تلمتری: همه‌ی گزینه‌های OpenTelemetry را صریحاً غیرفعال می‌کنیم.
#    این کار از فراخوانی _logs.get_logger با امضای ناسازگار جلوگیری می‌کند.
# ---------------------------------------------------------------------------
app = FastAPI(
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    telemetry={
        "tracing": False,
        "metrics": False,
        "logs": False,
        "operation_spans": False,
        "auto_configure": False,
    },
)

security = HTTPBasic()

def _text(res):
    return "\n".join(c.text for c in res.content if getattr(c, "type", None) == "text")
async def call(name, args):
    if SESSION is None: raise HTTPException(503, "engine not ready")
    async with LOCK:
        res = await SESSION.call_tool(name, args, read_timeout_seconds=timedelta(seconds=180))
    if getattr(res, "isError", False): raise HTTPException(502, _text(res) or "engine error")
    t = _text(res)
    try: return json.loads(t)
    except Exception: return {"raw": t}

def base_url(req: Request):
    proto = req.headers.get("x-forwarded-proto", req.url.scheme)
    host = req.headers.get("x-forwarded-host", req.headers.get("host", req.url.netloc))
    return f"{proto}://{host}"
def api_base(req: Request): return f"{base_url(req)}/{STATE['prefix']}"
def check_prefix(prefix: str):
    if prefix != STATE["prefix"]: raise HTTPException(404, "not found")
def file_url(req, path):
    try: rel = Path(path).resolve().relative_to(OUTPUT_ROOT.resolve())
    except Exception: return None
    return f"{api_base(req)}/files/{quote(str(rel))}"

def auth(cred: HTTPBasicCredentials = Depends(security)):
    ok = secrets.compare_digest(cred.username, DASH_USER) and secrets.compare_digest(cred.password, DASH_PASS)
    if not ok: raise HTTPException(401, "unauthorized", headers={"WWW-Authenticate": "Basic"})
    return cred

MODELS_TEXT = """Models & credit cost (video spends credits; images are free, daily quota):
- Omni 1.2 Flash (default video): 3-15 s. 720p = 3 credits/s up to 10 s, 6/s after (10 s=30, 15 s=60). 360p ~ 1/3 of that.
- Veo 3.1 (Fast/Quality/Lite): fixed 8 s clips. (Fast/Quality leaving Flow Dec 5.)
- Images: Nano Banana 2.1 / Pro / Imagen = 0 credits (daily image quota).
Always pass max_credits to cap video spend; the scene is skipped if Flow quotes more."""

@app.get("/healthz")
async def healthz(): return {"ok": True}

@app.get("/{prefix}/llms.txt", response_class=PlainTextResponse)
async def llms(prefix: str, req: Request):
    check_prefix(prefix); b = api_base(req)
    lines = [f"# flow-mcp API (base: {b})", "",
        "Endpoints (all under the current secret base above):",
        f"  POST {b}/generate/image   JSON {{prompt, aspect_ratio?, model?, reference_ids?[]}}",
        f"  POST {b}/generate/video   JSON {{prompt, aspect_ratio?, duration?, resolution?, model?, max_credits?, first_frame_id?, reference_ids?[]}}",
        f"  POST {b}/upload/reference multipart file -> {{id}}  (use id in reference_ids / first_frame_id)",
        f"  GET  {b}/credits          remaining credits / plan",
        f"  GET  {b}/files/<rel>      download a generated file", "",
        "Every generate response includes credits_remaining and file URLs.",
        "The secret path segment can be reset from the dashboard; llms.txt links always reflect the current path.", ""]
    if STATE["show_models"]: lines += [MODELS_TEXT, ""]
    return "\n".join(lines)

@app.get("/{prefix}/credits")
async def credits(prefix: str):
    check_prefix(prefix); s = await call("flow_status", {"detailed": True})
    return {"flow": s.get("flow", {}), "credits_remaining": (s.get("flow") or {}).get("credits")}

@app.post("/{prefix}/upload/reference")
async def upload(prefix: str, file: UploadFile = File(...)):
    check_prefix(prefix)
    ext = Path(file.filename or "ref.png").suffix or ".png"
    rid = uuid.uuid4().hex[:12]; dest = UPLOAD_DIR / f"{rid}{ext}"
    dest.write_bytes(await file.read())
    STATE["refs"][rid] = str(dest); save_state(STATE)
    return {"id": rid, "filename": file.filename}

def resolve_refs(ids): return [STATE["refs"][i] for i in (ids or []) if i in STATE["refs"]]

async def generate(req: Request, scene: dict, project: str):
    gen = await call("flow_generate", {"project": project, "scenes": [scene]})
    ids = [j["id"] for j in gen.get("jobs", [])]
    last = {}; deadline = time.time() + 900
    while time.time() < deadline:
        last = await call("flow_wait", {"job_ids": ids, "timeout_seconds": 40})
        if last.get("finished"): break
    files = [f for j in last.get("jobs", []) for f in j.get("files", [])]
    s = await call("flow_status", {"detailed": True}); flow = s.get("flow", {})
    return {"ok": True, "finished": last.get("finished", False),
            "jobs": last.get("jobs", []), "files": [u for u in (file_url(req, f) for f in files) if u],
            "credits_remaining": flow.get("credits"), "flow": flow}

@app.post("/{prefix}/generate/image")
async def gen_image(prefix: str, req: Request, body: dict):
    check_prefix(prefix)
    scene = {"prompt": body["prompt"], "type": "image"}
    for k in ("aspect_ratio", "model"):
        if body.get(k): scene[k] = body[k]
    if body.get("reference_ids"): scene["reference_images"] = resolve_refs(body["reference_ids"])
    return await generate(req, scene, body.get("project", "api"))

@app.post("/{prefix}/generate/video")
async def gen_video(prefix: str, req: Request, body: dict):
    check_prefix(prefix)
    scene = {"prompt": body["prompt"], "type": "video", "max_credits": int(body.get("max_credits", 25))}
    for k in ("aspect_ratio", "duration", "resolution", "model"):
        if body.get(k): scene[k] = body[k]
    if body.get("first_frame_id") in STATE["refs"]: scene["first_frame"] = STATE["refs"][body["first_frame_id"]]
    if body.get("reference_ids"): scene["reference_images"] = resolve_refs(body["reference_ids"])
    return await generate(req, scene, body.get("project", "api"))

@app.get("/{prefix}/files/{rel:path}")
async def files(prefix: str, rel: str):
    check_prefix(prefix)
    p = (OUTPUT_ROOT / rel).resolve()
    if not str(p).startswith(str(OUTPUT_ROOT.resolve())) or not p.is_file(): raise HTTPException(404, "not found")
    return FileResponse(p, media_type=mimetypes.guess_type(p)[0] or "application/octet-stream")

DASH = Template("""<!doctype html><html><head><meta charset=utf-8><title>flow-mcp gateway</title>
<style>body{font-family:system-ui;background:#0b0f14;color:#e6edf3;margin:0;padding:24px}
.card{background:#11161d;border:1px solid #232a33;border-radius:12px;padding:16px;margin:0 0 16px;max-width:860px}
h1{font-size:20px}code{background:#0b0f14;padding:2px 6px;border-radius:6px;word-break:break-all}
button{background:#238636;color:#fff;border:0;border-radius:8px;padding:8px 14px;cursor:pointer;margin-right:8px}
button.alt{background:#1f6feb}input{background:#0b0f14;color:#e6edf3;border:1px solid #232a33;border-radius:8px;padding:8px;width:100%}
label{display:block;margin:8px 0}small{color:#8b949e}</style></head><body>
<h1>flow-mcp API gateway</h1>
<div class=card><b>Public base</b><br><code>$base</code><br><br>
<b>API base (secret path)</b><br><code>$api</code><br><br>
<b>llms.txt</b><br><code>$llms</code><br><br>
<b>Dashboard</b><br><code>$base/dashboard</code></div>
<div class=card><form method=post action=/dashboard/reset style=display:inline>
<button>Reset secret path</button></form>
<form method=post action=/dashboard/toggle style=display:inline>
<button class=alt>Toggle models/credits in llms.txt (now: $show)</button></form>
<br><small>Reset changes the API path immediately; llms.txt links follow it. Dashboard URL stays the same.</small></div>
<div class=card><b>Engine status</b><pre id=status>loading…</pre></div>
<script>fetch('/dashboard/status').then(r=>r.json()).then(j=>{document.getElementById('status').textContent=JSON.stringify(j,null,2)}).catch(e=>{document.getElementById('status').textContent='error: '+e})</script>
</body></html>""")

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(req: Request, _=Depends(auth)):
    b = base_url(req)
    return DASH.substitute(base=b, api=f"{b}/{STATE['prefix']}", llms=f"{b}/{STATE['prefix']}/llms.txt",
                           show="ON" if STATE["show_models"] else "OFF")
@app.post("/dashboard/reset")
async def reset(_=Depends(auth)):
    STATE["prefix"] = secrets.token_urlsafe(9); save_state(STATE)
    return RedirectResponse("/dashboard", 303)
@app.post("/dashboard/toggle")
async def toggle(_=Depends(auth)):
    STATE["show_models"] = not STATE["show_models"]; save_state(STATE)
    return RedirectResponse("/dashboard", 303)
@app.get("/dashboard/status")
async def dash_status(_=Depends(auth)):
    try: s = await call("flow_status", {"detailed": False}); flow = s.get("flow", {})
    except Exception as e: flow = {"error": str(e)}
    return {"prefix": STATE["prefix"], "show_models": STATE["show_models"], "flow": flow}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")

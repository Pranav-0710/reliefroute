"""ReliefRoute API: FastAPI server for the multimodal disaster-relief logistics agent."""
import json
import logging
import os
import re
import secrets
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

import agent
import auth
import autopilot
import drill
import mcp_server
import ops
import roads

app = FastAPI(title="ReliefRoute")
log = logging.getLogger("reliefroute")


@app.middleware("http")
async def access_log(request: Request, call_next):
    """One line per API call (method, path, status, ms) with a request id that is also sent back as
    X-Request-ID. Paths under /driver and /track carry secret links, so only the first segment is logged."""
    rid, start = secrets.token_hex(4), time.time()
    parts = request.url.path.split("/")
    path = "/".join(parts[:3]) + "/…" if parts[1:2] in (["driver"], ["track"]) or parts[1:3] in (["api", "driver"], ["api", "track"]) else request.url.path
    try:
        response = await call_next(request)
    except Exception:
        log.exception("%s %s %s failed", rid, request.method, path)
        raise
    response.headers["X-Request-ID"] = rid
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")  # secret links must not leak in Referer headers
    if parts[1:2] in (["driver"], ["track"]) or parts[1:3] in (["api", "driver"], ["api", "track"]):
        response.headers.setdefault("Cache-Control", "no-store")
    log.info("%s %s %s -> %s in %d ms", rid, request.method, path, response.status_code, (time.time() - start) * 1000)
    return response
STATIC = Path(__file__).parent / "static"

# ---- rate limits ----------------------------------------------------------------------
# Per client IP, sliding window, per server instance. Protects the shared Gemini quota and memory
# of a public deployment; not a substitute for authentication.
LIMITS = {"dispatch": (8, 600), "train": (60, 600), "mcp": (10, 600), "reset": (5, 600),  # (requests, seconds)
          "report": (12, 600), "wave": (30, 600), "sitrep": (6, 600), "driver": (120, 600), "admin": (60, 600),
          "tick": (240, 600),
          "nudge": (60, 600),  # field pages wake the agent; it plans at most once per cool-down whoever asks
          "lookup": (900, 600),  # one driver page polls 40 times in 10 minutes, and a camp or carrier shares an address
          "drill": (6, 600)}
MCP_COSTLY_TOOLS = {"dispatch_relief", "parse_field_report", "train_agent"}
_hits: dict[tuple[str, str], list[float]] = {}
_hits_lock = threading.Lock()


def client_ip(request: Request) -> str:
    """The caller's address. X-Forwarded-For is client-supplied up to the proxies we run behind, so take the
    entry TRUST_PROXY_HOPS from the right (default 1: the address our own proxy saw), never the first one,
    which a caller could forge to dodge the rate limits."""
    hops = max(1, int(os.getenv("TRUST_PROXY_HOPS", "1") or 1))
    parts = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
    if parts:
        return parts[-hops] if len(parts) >= hops else parts[0]
    return request.client.host if request.client else "unknown"


def check_rate(request: Request, bucket: str):
    """Raises 429 with Retry-After when this client exceeded the bucket's limit."""
    limit, window = LIMITS[bucket]
    now, key = time.time(), (bucket, client_ip(request))
    with _hits_lock:
        recent = [t for t in _hits.get(key, []) if now - t < window]
        if len(recent) >= limit:
            retry = int(window - (now - recent[0])) + 1
            raise HTTPException(429, headers={"Retry-After": str(retry)},
                                detail=f"Rate limit: {limit} {bucket} requests per {window // 60} minutes "
                                       f"from one address. Try again in {retry} s.")
        recent.append(now)
        _hits[key] = recent


# ---- who is asking ---------------------------------------------------------------------------
def coordinator(request: Request) -> str:
    """Dependency for coordinator-only actions. With sign-in off (local, tests) the console is open."""
    try:
        return auth.coordinator(request.headers.get("authorization", "")) or "console"
    except auth.Denied as e:
        raise HTTPException(401, detail=str(e))


def is_coordinator(request: Request) -> bool:
    try:
        auth.coordinator(request.headers.get("authorization", ""))
        return True
    except auth.Denied:
        return False


@app.exception_handler(ops.OpsError)
def ops_conflict(request: Request, exc: ops.OpsError):
    return JSONResponse({"detail": str(exc)}, status_code=409)


class TrainReq(BaseModel):
    episodes: int = 5
    chaos: bool = True
    memory: dict | None = None  # browser's copy, restores learning after a serverless cold start


MAX_UPLOAD = 4 * 1024 * 1024  # per file; phones shrink photos before sending


async def _media(f: UploadFile | None, kind: str):
    """An uploaded photo (kind "image") or voice note ("audio"): checked for type and size before it is
    read into memory or handed to Gemini."""
    if f is None or not f.filename:
        return None
    mime = (f.content_type or "").split(";")[0].strip().lower()
    if not mime.startswith(kind + "/"):
        raise HTTPException(415, detail=f"The {'photo' if kind == 'image' else 'voice note'} must be an {kind} file.")
    data = await f.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, detail=f"Files can be at most {MAX_UPLOAD // 1024 // 1024} MB.")
    return (data, mime) if data else None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
def healthz():
    return {"ok": True, "llm": agent.llm_available(), "models": agent._models(),
            "rl_policy": agent.policy.available(), "gemini_budget": agent.budget_status(),
            "storage": ops.store.backend(), "road_router": roads.enabled(), "coordinator_sign_in": auth.enabled()}


@app.get("/api/metrics")
def metrics(request: Request):
    """Counts and the stock forecast, without places or links: safe to show anyone."""
    check_rate(request, "lookup")
    return ops.metrics(ops.load(ops.POLL_AGE_S))


@app.get("/api/ops/export")
def ops_export(request: Request, format: str = "csv", who: str = Depends(coordinator)):
    """After-action export for coordinators: a CSV of every stop or the whole operation as JSON, no tokens."""
    check_rate(request, "admin")
    st = ops.load()
    if format == "json":
        return JSONResponse(ops.export_json(st), headers={"Content-Disposition": 'attachment; filename="operation.json"'})
    if format != "csv":
        raise HTTPException(400, detail="format must be csv or json")
    return Response(ops.export_csv(st), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="stops.csv"'})


@app.get("/api/config")
def config():
    return {"firebase": auth.web_config()}


@app.get("/api/me")
def me(request: Request):
    try:
        email = auth.coordinator(request.headers.get("authorization", ""))
        return {"coordinator": True, "email": email, "sign_in": auth.enabled()}
    except auth.Denied as e:
        return {"coordinator": False, "email": None, "sign_in": True, "reason": str(e)}


@app.post("/api/dispatch")
async def dispatch(request: Request, text: str = Form(""), chaos: bool = Form(True), memory: str = Form(""),
                   image: UploadFile | None = File(None), audio: UploadFile | None = File(None)):
    check_rate(request, "dispatch")
    try:
        agent.sync_memory(json.loads(memory) if memory else None)
    except ValueError:
        pass
    heals: list[str] = []
    img, aud = await _media(image, "image"), await _media(audio, "audio")
    report = await run_in_threadpool(agent.intake, text, img, aud, heals)
    result = await run_in_threadpool(
        lambda: agent.run_episode(extra_needs=report["needs"], extra_hazards=report["hazards"], chaos=chaos,
                                  strategy="llm" if agent.llm_available() else None, use_maps=True,
                                  explore=False))
    result["heals"] = heals + result["heals"]
    return {"intake": report, **result, "memory": _memory_out(request)}


@app.post("/api/train")
def train(req: TrainReq, request: Request):
    check_rate(request, "train")
    agent.sync_memory(req.memory)
    # anyone may train the Simulator; only a coordinator's run may inform the live strategy choice
    episodes, last = agent.train(max(1, min(20, req.episodes)), req.chaos, trusted=is_coordinator(request))
    return {"episodes": episodes, "last": last, "memory": _memory_out(request)}


@app.get("/api/scenario")
def scenario():
    return agent.preview()


def _memory_out(request: Request, max_age=0):
    mem = agent.load_memory(max_age)
    return {**(mem if is_coordinator(request) else agent.public_memory(mem)),
            "live_choice": agent.choose_live_strategy(mem)}  # what the next live wave would use, and why


@app.get("/api/memory")
def memory(request: Request):
    return _memory_out(request, max_age=15)


@app.post("/api/memory/reset")
def memory_reset(request: Request, who: str = Depends(coordinator)):
    check_rate(request, "reset")
    agent.reset_memory()
    return _memory_out(request)


# ---- live operations ---------------------------------------------------------------------
def _ops_out(st, request):
    return {"ops": ops.view(st, is_coordinator(request)), "summary": ops.summary(st)}


@app.get("/report")
def reporter_page():
    return FileResponse(STATIC / "report.html")


@app.get("/sw.js")
def service_worker():
    """At the root, so that it may serve /report and /driver/... without signal."""
    return FileResponse(STATIC / "sw.js", media_type="text/javascript", headers={"Cache-Control": "no-cache"})


@app.get("/driver/{token}")
def driver_page(token: str):
    return FileResponse(STATIC / "driver.html")


@app.get("/track/{token}")
def track_page(token: str):
    return FileResponse(STATIC / "track.html")


@app.post("/api/reports")
async def submit_report(request: Request, text: str = Form(""), source: str = Form("console"),
                        lat: str = Form(""), lng: str = Form(""), rid: str = Form(""), age_min: int = Form(0),
                        image: UploadFile | None = File(None), audio: UploadFile | None = File(None)):
    """A field report from the console or the phone page: intake, then queue (or merge) as incidents.

    rid: the phone's own random id of this report. A phone that never heard our answer sends the report again;
    the same id then gets the first result. age_min: how long the report waited on the phone for signal."""
    check_rate(request, "report")
    rid = rid if re.fullmatch(r"[0-9a-f]{32}", rid) else ""
    repeat = await run_in_threadpool(ops.repeated_report, rid) if rid else None
    if repeat:
        return _report_out(repeat, {"summary": "", "language": "", "needs": [], "hazards": []}, [], [], repeat["ops"], request)
    img, aud = await _media(image, "image"), await _media(audio, "audio")
    if not (text.strip() or img or aud):
        raise HTTPException(400, detail="Send some text, a photo or a voice note.")
    heals: list[str] = []
    report = await run_in_threadpool(agent.intake, text, img, aud, heals)
    try:
        coords = (float(lat), float(lng)) if lat and lng else None
    except ValueError:
        coords = None
    out = await run_in_threadpool(ops.add_report, report, "phone" if source == "phone" else "console", coords,
                                  client=client_ip(request), rid=rid, age_min=age_min)
    st, rerouted = out["ops"], []
    if out["confirmed"]:  # a second report confirmed a hazard: trucks heading into it get new routes
        rr = await run_in_threadpool(ops.reroute_affected, out["confirmed"])
        heals += rr["heals"]
        rerouted, st = rr["rerouted"], ops.load()
    return _report_out(out, report, heals, rerouted, st, request)


def _report_out(out, report, heals, rerouted, st, request):
    return {"incidents": out["incidents"], "merged": [ops.merged_view(i) for i in out["merged"]], "track": out["track"],
            "track_url": f"/track/{out['track']}", "intake": report, "heals": heals,
            "confirmed": out["confirmed"], "unconfirmed": out["hazards"], "rerouted": rerouted,
            "wake": _wake(st), **_ops_out(st, request)}


@app.get("/api/ops")
def ops_state(request: Request):
    return _ops_out(ops.load(ops.POLL_AGE_S), request)


@app.post("/api/drill")
def run_drill(request: Request):
    """The whole loop on a sandbox operation, for anyone: nothing real is read or changed."""
    check_rate(request, "drill")
    return drill.run()


@app.post("/api/ops/wave")
def ops_wave(request: Request, who: str = Depends(coordinator)):
    check_rate(request, "wave")
    out = ops.run_wave(actor=who)
    return {**out, **_ops_out(out["ops"], request)}


@app.post("/api/ops/reset")
def ops_reset(request: Request, who: str = Depends(coordinator)):
    check_rate(request, "reset")
    return _ops_out(ops.reset(actor=who), request)


@app.post("/api/ops/sitrep")
def ops_sitrep(request: Request, who: str = Depends(coordinator)):
    check_rate(request, "sitrep")
    return ops.sitrep()


class DepotReq(BaseModel):
    name: str
    lat: float
    lng: float


class TruckReq(BaseModel):
    depot_id: str
    capacity: int = 250


class TruckPatch(BaseModel):
    capacity: int | None = None
    in_service: bool | None = None


class RestockReq(BaseModel):
    depot_id: str
    item: str
    qty: int
    note: str = ""


class ReasonReq(BaseModel):
    reason: str = ""


def _admin(request, who, fn, *args):
    check_rate(request, "admin")
    fn(*args, actor=who)
    return _ops_out(ops.load(), request)


@app.post("/api/ops/depots")
def add_depot(req: DepotReq, request: Request, who: str = Depends(coordinator)):
    return _admin(request, who, ops.add_depot, req.name, req.lat, req.lng)


@app.post("/api/ops/trucks")
def add_truck(req: TruckReq, request: Request, who: str = Depends(coordinator)):
    return _admin(request, who, ops.add_truck, req.depot_id, req.capacity)


@app.patch("/api/ops/trucks/{truck_id}")
def edit_truck(truck_id: str, req: TruckPatch, request: Request, who: str = Depends(coordinator)):
    return _admin(request, who, ops.set_truck, truck_id, req.capacity, req.in_service)


@app.post("/api/ops/restock")
def restock(req: RestockReq, request: Request, who: str = Depends(coordinator)):
    return _admin(request, who, ops.restock, req.depot_id, req.item, req.qty, req.note)


@app.post("/api/ops/hazards/{hazard_id}/clear")
def clear_hazard(hazard_id: str, request: Request, who: str = Depends(coordinator)):
    return _admin(request, who, ops.clear_hazard, hazard_id)


@app.post("/api/ops/hazards/{hazard_id}/confirm")
def confirm_hazard(hazard_id: str, request: Request, who: str = Depends(coordinator)):
    """Routes avoid the hazard from now on, and trucks already heading into it are rerouted."""
    check_rate(request, "admin")
    ops.confirm_hazard(hazard_id, actor=who)
    rr = ops.reroute_affected([hazard_id])
    return {"rerouted": rr["rerouted"], "heals": rr["heals"], **_ops_out(ops.load(), request)}


@app.post("/api/ops/incidents/{incident_id}/close")
def close_incident(incident_id: str, req: ReasonReq, request: Request, who: str = Depends(coordinator)):
    return _admin(request, who, ops.close_incident, incident_id, req.reason)


class PlaceReq(BaseModel):
    lat: float
    lng: float
    zone: str = ""


class SettleReq(BaseModel):
    delivered: bool


@app.post("/api/ops/incidents/{incident_id}/place")
def place_incident(incident_id: str, req: PlaceReq, request: Request, who: str = Depends(coordinator)):
    return _admin(request, who, ops.place_incident, incident_id, req.lat, req.lng, req.zone)


@app.post("/api/ops/incidents/{incident_id}/late-report")
def settle_late_report(incident_id: str, req: SettleReq, request: Request, who: str = Depends(coordinator)):
    return _admin(request, who, ops.settle_late_report, incident_id, req.delivered)


@app.post("/api/ops/routes/{route_id}/recall")
def recall_route(route_id: str, request: Request, who: str = Depends(coordinator)):
    check_rate(request, "admin")
    out = ops.recall_route(route_id, actor=who)
    return {"learned": out["learned"], **_ops_out(ops.load(), request)}


# ---- autopilot: the agent proposes (or sends) waves on its own --------------------------------------
class AutopilotReq(BaseModel):
    mode: str | None = None
    min_urgency: int | None = None
    max_wait_min: int | None = None


def agent_caller(request: Request) -> str:
    """A coordinator, or an external scheduler that knows AGENT_TICK_SECRET (so the agent keeps working
    while no console is open)."""
    secret, given = os.getenv("AGENT_TICK_SECRET", ""), request.headers.get("x-agent-secret", "")
    if secret and given and ops._same(given, secret):
        return "scheduler"
    return coordinator(request)


@app.put("/api/agent/autopilot")
def set_autopilot(req: AutopilotReq, request: Request, who: str = Depends(coordinator)):
    check_rate(request, "admin")
    autopilot.configure(req.mode, req.min_urgency, req.max_wait_min, actor=who)
    return _ops_out(ops.load(), request)


def _wake(st=None) -> bool:
    """Whether the autopilot has a plan due. Field pages that get wake=true call /api/agent/nudge, so the agent
    keeps working from field activity alone while no console is open and no scheduler is set up. Reads only."""
    st = st if st is not None else ops.load(ops.POLL_AGE_S)
    return autopilot.should_plan(st, ops._now())[0]


@app.post("/api/agent/nudge")
def agent_nudge(request: Request):
    """One autopilot tick for anyone. Safe in public: a tick only plans when the autopilot's own rules say a plan is
    due (mode, urgency, waiting time, idle trucks), never twice within the cool-down, and under a lease. The answer
    says only whether it acted: the plan itself is for coordinators."""
    check_rate(request, "nudge")
    ops.resume_reroutes(ops.load(ops.POLL_AGE_S))
    return {"acted": autopilot.tick()["acted"]}


@app.post("/api/agent/tick")
def agent_tick(request: Request, who: str = Depends(agent_caller)):
    check_rate(request, "tick")
    ops.resume_reroutes(ops.load(ops.POLL_AGE_S))
    out = autopilot.tick()
    return {**out, **(_ops_out(ops.load(), request) if out["acted"] else {})}


@app.post("/api/proposals/{proposal_id}/approve")
def approve_proposal(proposal_id: str, request: Request, who: str = Depends(coordinator)):
    check_rate(request, "wave")
    out = autopilot.approve(proposal_id, actor=who)
    return {**out, **_ops_out(out["ops"], request)}


@app.post("/api/proposals/{proposal_id}/reject")
def reject_proposal(proposal_id: str, req: ReasonReq, request: Request, who: str = Depends(coordinator)):
    check_rate(request, "admin")
    autopilot.reject(proposal_id, req.reason, actor=who)
    return _ops_out(ops.load(), request)


# ---- drivers and reporters (no sign-in: the link itself is the secret) ----------------------------
class StopReq(BaseModel):
    outcome: str
    qty: int | None = None
    note: str = ""
    lat: float | None = None
    lng: float | None = None
    route_id: str | None = None  # the route the driver saw when they tapped


@app.get("/api/driver/{token}")
def driver_state(token: str, request: Request):
    check_rate(request, "lookup")
    out = ops.driver_view(token, ops.POLL_AGE_S)
    if out is None:
        raise HTTPException(404, detail="Unknown driver link. Ask the coordinator for your truck's link.")
    if ops.resume_reroutes(ops.load(ops.POLL_AGE_S)):
        out = ops.driver_view(token)
    return {**out, "wake": _wake()}


@app.post("/api/driver/{token}/stops/{n}")
def driver_stop(token: str, n: int, req: StopReq, request: Request):
    check_rate(request, "driver")
    if ops.driver_view(token) is None:
        raise HTTPException(404, detail="Unknown driver link.")
    coords = (req.lat, req.lng) if req.lat is not None and req.lng is not None else None
    out = ops.driver_update(token, n, req.outcome, req.qty, req.note, coords, req.route_id)
    rr = ops.reroute_affected([out["hazard"]] if out["hazard"] else [])  # a blocked road reroutes every truck behind it
    return {"learned": out["learned"], "closed": bool(out["closed"]), "late": out["late"], "rerouted": rr["rerouted"],
            "wake": _wake(), **ops.driver_view(token)}


@app.get("/api/track/{token}")
def track_state(token: str, request: Request):
    check_rate(request, "lookup")
    out = ops.track_view(token)
    if out is None:
        raise HTTPException(404, detail="Unknown tracking link.")
    return {**out, "wake": _wake()}


@app.post("/mcp")
async def mcp(request: Request):
    """MCP Streamable HTTP endpoint (stateless, JSON responses)."""
    try:
        payload = await request.json()
    except ValueError:
        return JSONResponse(mcp_server.error(None, -32700, "Parse error"), status_code=400)
    messages = payload if isinstance(payload, list) else [payload]
    costly = [m for m in messages if isinstance(m, dict) and m.get("method") == "tools/call"
              and isinstance(m.get("params"), dict) and m["params"].get("name") in MCP_COSTLY_TOOLS]
    for m in costly:
        try:
            check_rate(request, "mcp")
        except HTTPException as e:
            return JSONResponse(mcp_server.error(m.get("id"), -32000, e.detail), status_code=429, headers=e.headers)
    if isinstance(payload, list):
        out = [r for r in [await run_in_threadpool(mcp_server.handle, m) for m in payload] if r is not None]
        return JSONResponse(out) if out else Response(status_code=202)
    out = await run_in_threadpool(mcp_server.handle, payload)
    return JSONResponse(out) if out is not None else Response(status_code=202)


@app.get("/mcp")
def mcp_stream():
    return Response(status_code=405)  # stateless server: no server-initiated SSE stream


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8080")))

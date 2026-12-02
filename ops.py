"""Live operations: the real dispatch loop.

    field report -> incident queue (duplicates merged; the reporter gets a tracking link)
    -> wave: the agent plans over the waiting incidents with the idle trucks and current stock, on
       real road distances that go around every reported hazard (roads.py)
    -> each truck with stops gets a route; stock is loaded and the truck is out until the route closes
    -> the driver opens the truck's link, follows the road geometry and marks every stop delivered,
       failed or road blocked
    -> outcomes flow back: failed and blocked stops return to the queue, a blocked road becomes a
       hazard that every route avoids and trucks already heading into it are rerouted from where
       they are (reroute_affected), undelivered cargo goes back into stock, and the agent learns
       its real ETA error, field results per strategy and field lessons (agent.record_field_route)
    -> autopilot.py decides by itself when the next wave is due (plan_wave now, commit_wave on approval)

Coordinators manage depots, trucks and incoming supplies at runtime.
State is one JSON document, "ops", in Firestore when configured (shared by every server instance) or
a local file; every change is an atomic read-modify-write through store.update.
"""
import contextvars
import copy
import hashlib
import json
import math
import os
import re
import secrets
import time

import agent
import roads
import store
from env import DEPOTS, ITEMS, TRUCK_CAPACITY, TRUCKS_PER_DEPOT, ZONES, ReliefEnv, _segment_hits, _xy, road_distances

SCHEMA = 2
OPS_STOCK = 400  # units of each item per depot when an operation starts
LOW_STOCK = 100
CHENNAI = (12.8, 13.35, 80.0, 80.4)  # lat min, lat max, lng min, lng max
SERVICE_MIN = 10  # unloading time per stop
DUP_KM = 0.5  # two GPS positions this close, same item, still open, within DUP_WINDOW_S -> the same need
DUP_GUESS_KM = 1.5  # when a position was guessed from a place name
DUP_WINDOW_S = 12 * 3600
KEEP_SHAPES = 20  # closed routes that keep their road geometry
# The operation is one document (Firestore caps a document at 1 MiB), so finished work is trimmed. Totals of
# what was trimmed stay in st["archive"], so the summary still counts the whole operation.
KEEP_INCIDENTS = 300  # finished requests kept for the console and tracking links
KEEP_ROUTES = 100  # closed routes kept
KEEP_WAVES = 100
KEEP_RESTOCKS = 200
KEEP_HAZARDS = 100  # cleared hazards kept
AGE_STEP_MIN = 60  # a waiting request counts one urgency level higher for every hour it waits (never above 5)
FORECAST_WINDOW_H = 6  # demand is measured over the last few hours
ARCHIVE = {"incidents": 0, "delivered": 0, "units_delivered": 0, "waves": 0}
BLOCKED_RADIUS_KM = 0.5
GPS_FAR_KM = 4.0  # a phone further than this from the place its report names is reporting for somewhere else
CONFIRM_KM = 1.0  # a second report of a hazard this close confirms the first
OUTCOMES = ("delivered", "failed", "blocked")
GAVE_UP = ("skipped", "unreachable")  # stops the server closed without hearing from the driver
NO_ROUTER = "road routing is switched off"
MAX_REROUTES = 5  # trucks rerouted per new hazard; the rest keep their route and see the hazard on the map
REROUTE_MARGIN_KM = 0.1
REROUTE_TRIES = 3  # a route that changes while its new road is computed is computed again
RESUME_AFTER_S = 60  # rerouting that a timeout, a crash or a dead router left unfinished is picked up again
RESUME_TRIES = 5
POLL_AGE_S = 4  # polling pages may share what this instance read up to this long ago
AUTOPILOT = {"mode": "off", "min_urgency": 4, "max_wait_min": 30, "dirty": None, "lease_until": 0,
             "lease_id": None, "taking": None, "last_plan_at": 0, "considered": [], "approved": 0}  # see autopilot.py
_skew: contextvars.ContextVar = contextvars.ContextVar("skew", default=0)  # seconds a drill is ahead of the clock


class OpsError(Exception):
    """A request that conflicts with the current operation (shown to the user as is)."""


def _path():
    return os.getenv("OPS_PATH") or ("/tmp/ops.json" if os.getenv("VERCEL") else "ops.json")


def _token():
    return secrets.token_urlsafe(12)


def _now():
    return int(time.time()) + _skew.get()


def _same(a, b):
    """Constant-time comparison that also takes non-ASCII input (a mangled link is unknown, not an error)."""
    return secrets.compare_digest(a.encode(), b.encode())


def _new_truck(truck_id, depot_id, capacity=TRUCK_CAPACITY):
    return {"id": truck_id, "depot_id": depot_id, "capacity": capacity, "status": "idle", "route_id": None,
            "token": _token()}


def new_state():
    return {"schema": SCHEMA, "version": 0, "started": _now(), "next_id": 1, "next_route": 1, "next_hazard": 1,
            "depots": [{"id": i, "name": n, "lat": la, "lng": lo, "stock": {it: OPS_STOCK for it in ITEMS}}
                       for i, n, la, lo in DEPOTS],
            "trucks": [_new_truck(f"{i}-T{k + 1}", i) for i, *_ in DEPOTS for k in range(TRUCKS_PER_DEPOT)],
            "incidents": [], "reports": [], "routes": [], "hazards": [], "waves": [], "restocks": [], "log": [],
            "autopilot": copy.deepcopy(AUTOPILOT), "proposals": [], "archive": dict(ARCHIVE)}


def _fill(st):
    """Keys added after schema 2 shipped get their defaults, so a running operation is never wiped."""
    st.setdefault("proposals", [])
    arc = st.setdefault("archive", {})
    for k, v in ARCHIVE.items():
        arc.setdefault(k, v)
    ap = st.setdefault("autopilot", {})
    for k, v in AUTOPILOT.items():
        ap.setdefault(k, copy.deepcopy(v))
    return st


def _update(mutate):
    """Atomic read-modify-write of the operation; mutate(state) edits in place and returns a value.
    Raising OpsError inside mutate aborts without writing."""
    def guarded(st):
        if st.get("schema") != SCHEMA:  # first use, or a document from an older version
            version = st.get("version", 0)
            st.clear()
            st.update(new_state(), version=version)
        out = mutate(_fill(st))
        _prune(st)
        st["version"] += 1
        return out
    return store.update("ops", _path(), new_state, guarded)


def load(max_age=0):
    """max_age: only for pages that poll (see store.read). Everything that decides or writes reads fresh."""
    st = store.read("ops", _path(), new_state, max_age)
    return _fill(st) if st.get("schema") == SCHEMA else _update(lambda s: s)


def reset(actor="console"):
    def fresh(st):
        version = st["version"]  # keep counting so the version never goes backwards
        st.clear()
        st.update(new_state(), version=version)
        _log(st, actor, "Started a new operation")
        return st
    return _update(fresh)


# ---- helpers -------------------------------------------------------------------------------
def _in_chennai(lat, lng):
    return CHENNAI[0] < lat < CHENNAI[1] and CHENNAI[2] < lng < CHENNAI[3]


def _km(a, b):
    (x1, y1), (x2, y2) = _xy(*a), _xy(*b)
    return math.hypot(x2 - x1, y2 - y1)


def _log(st, actor, text):
    st["log"] = (st["log"] + [{"at": _now(), "by": actor or "console", "text": text}])[-200:]


def _set_status(inc):
    if inc["closed"]:
        inc["status"] = "closed"
    elif inc["qty"] > 0:
        inc["status"] = "waiting"  # may also have part of it on a truck (assigned > 0)
    elif inc["assigned"] > 0:
        inc["status"] = "en_route"
    else:
        inc["status"] = "delivered"


def _find(items, key, value):
    return next((x for x in items if x[key] == value), None)


def _eta_at(route, stop):
    """Expected arrival as a time (stops planned before eta_at existed only have minutes after dispatch)."""
    return stop.get("eta_at") or route["created_at"] + stop["eta_min"] * 60


def _active_hazards(st):
    return [h for h in st["hazards"] if h["active"]]


def _routing_hazards(st):
    """Hazards routes go around: confirmed ones. One unconfirmed report must not wall off a road."""
    return [h for h in st["hazards"] if h["active"] and h.get("verified", True)]


def _add_hazard(st, label, lat, lng, radius_km, source, verified=True):
    h = {"id": f"H{st['next_hazard']}", "label": str(label)[:80], "lat": lat, "lng": lng,
         "radius_km": radius_km, "source": source, "reported_at": _now(), "active": True,
         "verified": verified, "confirmations": 1}
    st["next_hazard"] += 1
    st["hazards"].append(h)
    if verified:
        _needs_reroute(st, h["id"])
    return h


def _needs_reroute(st, hazard_id):
    """Routes must avoid this hazard from now on. Remembered until reroute_affected has finished with it, so a
    request that times out halfway does not leave trucks driving into it (resume_reroutes)."""
    st.setdefault("reroute_pending", {})[hazard_id] = {"at": _now(), "tries": 0}


def _dirty(st, why):
    """Something changed that may make a new wave worth planning (autopilot.py picks it up)."""
    st["autopilot"]["dirty"] = str(why)[:120]


def _more_to_send_with(st, why):
    """New stock or trucks matter to the autopilot only while someone is waiting."""
    if any(ready_to_send(i) for i in st["incidents"]):
        _dirty(st, why)


def light_plans(plans):
    """A decided proposal keeps what it was, not its road geometry (keeps the document small)."""
    return [{**p, "shape": []} for p in plans]


def withdraw_proposals(st, why):
    """A pending proposal that events have overtaken must not block the agent's next one, or be approved."""
    gone = [p for p in st["proposals"] if p["status"] == "pending"]
    for p in gone:
        p.update(status="withdrawn", reason=why, decided_at=_now(), plans=light_plans(p["plans"]))
    return bool(gone)


# ---- field reports ----------------------------------------------------------------------------
def _duplicate_of(st, item, zone, lat, lng, gps, now, guessed=False):
    """An open incident for the same item at the same place, reported recently: the same need reported
    twice. Two GPS positions must be within DUP_KM; a position guessed from a place name is only as
    precise as the locality, so then the same locality (or DUP_GUESS_KM) is enough. A request with no
    known place is never merged: "somewhere in Chennai" is not the same place twice."""
    if guessed:
        return None

    def same_place(i, km):
        if gps and i["located_by"] == "gps":
            return km <= DUP_KM
        return km <= DUP_GUESS_KM or i["zone"].strip().lower() == str(zone).strip().lower()
    near = [(_km((lat, lng), (i["lat"], i["lng"])), i) for i in st["incidents"]
            if i["item"] == item and not i["closed"] and (i["qty"] > 0 or i["assigned"] > 0)
            and i["located_by"] != "guess" and now - i["reported_at"] <= DUP_WINDOW_S]
    near = [x for x in near if same_place(x[1], x[0])]
    return min(near, key=lambda x: x[0])[1] if near else None


def merged_view(inc):
    """What a reporter may learn about a request someone else made: never their words or exact position."""
    return {k: inc[k] for k in ("id", "zone", "item", "requested", "reports")}


def repeated_report(rid, st=None):
    """What add_report answered the first time, for a phone that sends the same report (same rid) again."""
    st = st or load()
    rep = next((r for r in st["reports"] if r.get("rid") == rid), None)
    if not rep:
        return None
    incs = [i for i in (_find(st["incidents"], "id", k) for k in rep["incidents"]) if i]
    return {"incidents": [i for i in incs if i["id"] in rep["made"]], "merged": [i for i in incs if i["id"] not in rep["made"]],
            "track": rep["token"], "confirmed": [], "hazards": [], "ops": st}


def add_report(report, source="console", coords=None, actor=None, client=None, rid="", age_min=0):
    """Turn an intake result into incidents (or merge it into existing ones) and give the reporter a
    tracking token. A phone's GPS position is more precise than a place name and replaces its coordinates,
    unless it is more than GPS_FAR_KM away: then the report is about somewhere else and the named place counts.

    A hazard from a report starts unconfirmed: it is shown, but routes only avoid it once a second
    source, a driver or a coordinator confirms it. A second source is another report from another
    client (its address, kept only as a salted hash), so a report cannot confirm itself and neither can
    a phone repeating one. Returns the ids of hazards this report confirmed."""
    gps = coords if coords and _in_chennai(*coords) else None
    now, track = _now(), _token()
    written = now - 60 * max(0, min(DUP_WINDOW_S // 60, age_min))  # the need is as old as the report, not as its signal

    def add(st):
        again = repeated_report(rid, st) if rid else None
        if again:  # both copies were being read at the same time
            return again
        made, merged = [], []
        for n in report["needs"]:
            located = n.get("located", "report")
            away = _km(gps, (n["lat"], n["lng"])) if gps and located != "guess" else 0
            here = gps if away <= GPS_FAR_KM else None
            lat, lng = here or (n["lat"], n["lng"])
            located = "gps" if here else located
            dup = _duplicate_of(st, n["item"], n["zone"], lat, lng, bool(here), now, guessed=located == "guess")
            if dup:  # the larger figure wins: two people describing one need must not send two trucks
                extra = max(0, n["qty"] - dup["requested"])
                worse = n["urgency"] > dup["urgency"] or extra > 0
                dup.update(requested=dup["requested"] + extra, qty=dup["qty"] + extra,
                           urgency=max(dup["urgency"], n["urgency"]), reports=dup["reports"] + 1)
                if here and dup["located_by"] != "gps":
                    dup.update(lat=lat, lng=lng, located_by="gps")
                _set_status(dup)
                if worse and dup["qty"] > 0 and dup["urgency"] >= st["autopilot"]["min_urgency"]:
                    _dirty(st, f"{dup['id']} {dup['zone']} got worse: urgency {dup['urgency']}, {dup['qty']} {dup['item']}")
                merged.append(dup)
                continue
            inc = {"id": f"I{st['next_id']}", "zone": n["zone"], "lat": lat, "lng": lng, "item": n["item"],
                   "requested": n["qty"], "qty": n["qty"], "assigned": 0, "delivered": 0, "urgency": n["urgency"],
                   "status": "waiting", "closed": False, "source": source, "reports": 1,
                   "summary": str(report.get("summary", ""))[:200], "evidence": str(n.get("evidence", ""))[:200],
                   "note": "location unknown: check before dispatching" if located == "guess" else
                           f"reported from a phone {away:.0f} km away" if away > GPS_FAR_KM else "",
                   "located_by": located, "reported_at": written, "delivered_at": None}
            st["next_id"] += 1
            st["incidents"].append(inc)
            made.append(inc)
        hazards, confirmed = [], []
        who = hashlib.sha256((st.setdefault("client_salt", _token()) + client).encode()).hexdigest()[:16] if client else None
        earlier = _active_hazards(st)
        for h in report.get("hazards", []):
            here = (h["lat"], h["lng"]) if h["lat"] is not None else gps  # "the road here is flooded"
            if not here or not _in_chennai(*here) or any(_km((x["lat"], x["lng"]), here) <= CONFIRM_KM for x in hazards):
                continue  # outside the area, or this report naming one hazard twice
            near = next((x for x in earlier if _km((x["lat"], x["lng"]), here) <= CONFIRM_KM), None)
            if near:  # the same hazard reported again
                if who and who in near.get("reporters", []):
                    continue
                near["confirmations"] = near.get("confirmations", 1) + 1
                near.setdefault("reporters", []).extend([who] if who else [])
                if not near.get("verified", True):
                    near["verified"] = True
                    _needs_reroute(st, near["id"])
                    confirmed.append(near["id"])
                    _log(st, actor or source, f"{near['id']} confirmed by a second report: routes now avoid it")
                continue
            new = _add_hazard(st, h.get("label", "Reported hazard"), *here, 0.8, source, verified=False)
            new["reporters"] = [who] if who else []
            hazards.append(new)
        st["reports"] = (st["reports"] + [{"token": track, "at": now, "source": source,
                                           "summary": str(report.get("summary", ""))[:200],
                                           "incidents": [i["id"] for i in made + merged],
                                           "made": [i["id"] for i in made], "rid": rid,
                                           "hazards": len(hazards) + len(confirmed)}])[-500:]
        parts = [f"{len(made)} new"] + ([f"{len(merged)} merged into {', '.join(i['id'] for i in merged)}"] if merged else [])
        parts += [f"{len(hazards)} unconfirmed hazard(s)"] if hazards else []
        _log(st, actor or source, f"Report from {source}: {' · '.join(parts)}")
        return {"incidents": made, "merged": merged, "track": track, "confirmed": confirmed,
                "hazards": [h["id"] for h in hazards], "ops": st}
    return _update(add)


def track_view(token):
    """What a reporter may see about their own report."""
    st = load(POLL_AGE_S)
    rep = next((r for r in st["reports"] if _same(r["token"], token)), None)
    if not rep:
        return None
    out = []
    for iid in rep["incidents"]:
        inc = _find(st["incidents"], "id", iid)
        if not inc:
            continue
        trips = [{"truck": r["truck_id"], "qty": s["qty"], "status": s["status"], "at": s["at"],
                  "eta_at": _eta_at(r, s) if s["status"] == "pending" else None}
                 for r in st["routes"] for s in r["stops"] if s["incident_id"] == iid]
        out.append({k: inc[k] for k in ("id", "zone", "item", "requested", "qty", "assigned", "delivered", "urgency",
                                        "status", "reports", "reported_at", "delivered_at")} | {"trips": trips})
    return {"report": {k: rep[k] for k in ("at", "source", "summary", "hazards")}, "incidents": out}


# ---- dispatch waves --------------------------------------------------------------------------
def ready_to_send(inc):
    """No truck goes to a request with no known place, or one a driver may already have served (a late
    report on hold): a coordinator settles those first."""
    return inc["qty"] > 0 and not inc["closed"] and inc["located_by"] != "guess" and not inc.get("hold")


def aged_urgency(inc, now=None):
    """Urgency for planning: the reported level plus one for each AGE_STEP_MIN the request has waited, so a
    low-urgency need is not passed over forever by newer, more urgent ones. The stored urgency is unchanged."""
    waited = ((now or _now()) - inc["reported_at"]) // 60
    return min(5, inc["urgency"] + max(0, waited // AGE_STEP_MIN))


def plan_wave(st, heals):
    """Plan one wave over the incidents ready to send with the idle trucks. Writes nothing: commit_wave sends
    the trucks out, now (a coordinator's wave) or later (an autopilot proposal someone approves)."""
    waiting = [i for i in st["incidents"] if ready_to_send(i)]
    parked = sum(i["qty"] > 0 and not i["closed"] for i in st["incidents"]) - len(waiting)
    idle = [t for t in st["trucks"] if t["status"] == "idle"]
    if not waiting:
        raise OpsError(f"{parked} waiting request(s) need you first: set the place, or check the late report."
                       if parked else "No waiting incidents to dispatch.")
    if not idle:
        raise OpsError("Every truck is out on a route. Wait for a driver to finish, recall a route, or add a truck.")
    if parked:
        heals.append(f"{parked} request(s) left out of this wave: they need a place set or a late report checked")
    hazards = _routing_hazards(st)
    depots = [{**d, "trucks": [t["id"] for t in idle if t["depot_id"] == d["id"]],
               "capacity": {t["id"]: t["capacity"] for t in idle if t["depot_id"] == d["id"]}} for d in st["depots"]]
    now = _now()
    needs = [{k: i[k] for k in ("id", "zone", "lat", "lng", "item", "qty", "requested")} | {"urgency": aged_urgency(i, now)}
             for i in waiting]

    road = None
    try:
        road = roads.table([(d["lat"], d["lng"]) for d in depots if d["trucks"]] +
                           [(n["lat"], n["lng"]) for n in needs], hazards)
        if road is None and roads.enabled():
            heals.append("Too many stops for one road-distance request -> straight-line estimates for planning")
    except Exception as e:
        heals.append(f"Road router unavailable ({str(e)[:70]}) -> straight-line estimates for planning")

    mem = agent.load_memory()
    choice, factor = agent.choose_live_strategy(mem), mem["eta_factor"]
    strategy = choice["strategy"]
    with road_distances(road):
        env = ReliefEnv()
        obs = env.reset(n_needs=0, chaos=False, random_hazards=False, extra_hazards=hazards, extra_needs=needs,
                        depots=depots)
        action, why = agent.plan_round(obs, strategy, mem["field"]["lessons"], heals)
        info = env.step({"assignments": action})["info"]

    incs = {i["id"]: i for i in waiting}
    plans, blocked = [], list(info["blocked"])
    for tid in dict.fromkeys(d["truck_id"] for d in info["delivered"]):
        legs = sorted((d for d in info["delivered"] if d["truck_id"] == tid), key=lambda d: d["stop"])
        depot = _find(st["depots"], "id", legs[0]["depot_id"])
        origin = (depot["lat"], depot["lng"])
        found = _replan(origin, [incs[d["need_id"]] for d in legs], hazards)
        if "error" in found:  # no answer from the router, which is not the same as "no road"
            if found["error"] != NO_ROUTER:
                heals.append(f"Road route for {tid} failed ({found['error']}) -> straight-line estimate")
            r = roads.estimate([origin] + [(incs[d["need_id"]]["lat"], incs[d["need_id"]]["lng"]) for d in legs])
        else:  # the router says no road reaches these stops: no truck goes, they stay queued
            cut = {i["id"] for i in found["drop"]}
            ids = [h["id"] for h in hazards]
            for d in (d for d in legs if d["need_id"] in cut):
                blocked.append({"need_id": d["need_id"], "depot_id": depot["id"], "hazards": ids})
                heals.append(f"No road reaches {incs[d['need_id']]['zone']} around {', '.join(ids)} -> stays queued")
            legs = [d for d in legs if d["need_id"] not in cut]
            if not legs:
                continue
            r = found["route"]
        elapsed, stops = 0.0, []
        for k, (d, leg) in enumerate(zip(legs, r["legs"])):
            elapsed += leg["minutes"] + (SERVICE_MIN if k else 0)  # unloading at each earlier stop
            inc = incs[d["need_id"]]
            stops.append({"n": k + 1, "incident_id": inc["id"], "zone": inc["zone"], "item": d["item"], "qty": d["qty"],
                          "lat": inc["lat"], "lng": inc["lng"], "km": leg["km"], "eta_raw": round(elapsed, 1),
                          "eta_min": round(elapsed * factor), "status": "pending", "delivered_qty": 0, "note": "",
                          "at": None})
        plans.append({"truck_id": tid, "depot_id": depot["id"], "km": r["km"], "minutes": round(r["minutes"] * factor),
                      "source": r["source"], "shape": r["shape"], "stops": stops})
    return {"plans": plans, "info": {"blocked": blocked, "no_truck": info["no_truck"], "stockout": info["stockout"]},
            "strategy": strategy, "reasoning": why, "strategy_why": choice["why"],
            "scores": {s: v["expected"] for s, v in choice["scores"].items()}, "eta_factor": factor,
            "road": road is not None, "needs": [n["id"] for n in needs], "hazards": [h["id"] for h in hazards]}


def commit_wave(planned, actor, heals, hook=None):
    """Send out the trucks of a planned wave, re-validated on fresh data: reports, drivers and other
    waves may have changed things since it was planned. hook(st, wave) runs in the same atomic write
    (raising OpsError there cancels the whole wave)."""
    plans, strategy, factor, now = planned["plans"], planned["strategy"], planned["eta_factor"], _now()

    def apply(st):
        wave_no = st["archive"]["waves"] + len(st["waves"]) + 1
        trucks = {t["id"]: t for t in st["trucks"]}
        live = {i["id"]: i for i in st["incidents"]}
        made = []
        for p in plans:
            t = trucks.get(p["truck_id"])
            if not t or t["status"] != "idle":
                heals.append(f"{p['truck_id']} became busy while this wave was planned -> its stops stay queued")
                continue
            route_id = f"R{st['next_route']}"
            stock = _find(st["depots"], "id", p["depot_id"])["stock"]
            kept = []
            for s in p["stops"]:
                inc = live.get(s["incident_id"])
                q = min(s["qty"], inc["qty"] if inc and ready_to_send(inc) else 0, stock.get(s["item"], 0))
                if q <= 0:
                    continue
                stock[s["item"]] -= q
                inc["qty"] -= q
                inc["assigned"] += q
                inc["note"] = f"{route_id}: {t['id']} stop {s['n']}, ETA {s['eta_min']} min"
                _set_status(inc)
                kept.append({**s, "qty": q, "eta_at": now + s["eta_min"] * 60})
            if not kept:
                continue
            st["next_route"] += 1
            route = {"id": route_id, "wave": wave_no, "truck_id": t["id"], "depot_id": p["depot_id"], "status": "active",
                     "created_at": now, "closed_at": None, "strategy": strategy, "km": p["km"], "minutes": p["minutes"],
                     "source": p["source"], "shape": p["shape"], "eta_factor": factor, "stops": kept,
                     "rev": 1, "reroutes": [], "warning": None, "last_pos": None}
            t.update(status="on_route", route_id=route_id)
            st["routes"].append(route)
            made.append(route)
        for b in planned["info"]["blocked"]:
            if b["need_id"] in live:
                live[b["need_id"]]["note"] = f"wave {wave_no}: no road route around {', '.join(b['hazards'])}; retry next wave"
        for b in planned["info"]["no_truck"] + planned["info"]["stockout"]:
            inc = live.get(b["need_id"])
            if inc and inc["qty"] > 0:
                inc["note"] = f"wave {wave_no}: no free truck or stock at {b['depot_id']}; retry next wave"
        _prune_shapes(st)
        wave = {"n": wave_no, "at": now, "strategy": strategy, "reasoning": planned["reasoning"],
                "strategy_why": planned.get("strategy_why", ""), "scores": planned.get("scores", {}),
                "open_before": len(planned["needs"]), "routes": len(made), "stops": sum(len(r["stops"]) for r in made),
                "units": sum(s["qty"] for r in made for s in r["stops"]),
                "left_waiting": sum(1 for i in st["incidents"] if i["qty"] > 0 and not i["closed"]),
                "road": planned["road"], "by": actor or "console"}
        if hook:
            hook(st, wave)
        st["waves"].append(wave)
        _log(st, actor, f"Wave {wave_no}: {wave['routes']} route(s), {wave['units']} units, strategy {strategy}")
        return {"wave": wave, "routes": made, "ops": st,
                "new_hazards": [h["id"] for h in _routing_hazards(st) if h["id"] not in planned["hazards"]]}
    out = _update(apply)
    if not out["routes"]:
        heals.append("No truck could take any stop this wave (stock or capacity) -> incidents stay queued")
    elif out["new_hazards"]:  # confirmed after this plan was made (a proposal can wait 10 minutes)
        try:
            rr = reroute_affected(out["new_hazards"], actor)
            heals += rr["heals"]
            ids = {r["id"] for r in out["routes"]}
            fresh = load()
            out.update(ops=fresh, routes=[r for r in fresh["routes"] if r["id"] in ids], rerouted=rr["rerouted"])
        except Exception as e:
            heals.append(f"Rerouting around {', '.join(out['new_hazards'])} failed ({str(e)[:70]}) -> check these routes")
    return {**out, "strategy": strategy, "reasoning": planned["reasoning"], "strategy_why": planned.get("strategy_why", ""),
            "heals": heals, "plan": planned["info"]}


def run_wave(actor="console"):
    """Plan one wave over every waiting incident with the idle trucks, then send each truck out."""
    heals = []

    def overtakes(st, wave):
        withdraw_proposals(st, f"wave {wave['n']} was sent")
    return commit_wave(plan_wave(load(), heals), actor, heals, hook=overtakes)


def _prune(st):
    """Drop the oldest finished work beyond the KEEP_* limits; nothing still in play is ever removed."""
    arc = st["archive"]
    busy = {s["incident_id"] for r in st["routes"] if r["status"] == "active" for s in r["stops"]}
    busy |= {i["id"] for i in st["incidents"] if i.get("hold")}
    done = [i for i in st["incidents"] if i["id"] not in busy and (i["closed"] or (i["qty"] == 0 and i["assigned"] == 0))]
    drop = {i["id"] for i in done[:max(0, len(done) - KEEP_INCIDENTS)]}
    if drop:
        for i in st["incidents"]:
            if i["id"] in drop:
                arc["incidents"] += 1
                arc["delivered"] += i["status"] == "delivered"
                arc["units_delivered"] += i["delivered"]
        st["incidents"] = [i for i in st["incidents"] if i["id"] not in drop]
    held = {i["hold"]["route"] for i in st["incidents"] if i.get("hold")}
    closed = [r for r in st["routes"] if r["status"] != "active" and r["id"] not in held]
    drop = {r["id"] for r in closed[:max(0, len(closed) - KEEP_ROUTES)]}
    if drop:
        st["routes"] = [r for r in st["routes"] if r["id"] not in drop]
    if len(st["waves"]) > KEEP_WAVES:
        arc["waves"] += len(st["waves"]) - KEEP_WAVES
        st["waves"] = st["waves"][-KEEP_WAVES:]
    st["restocks"] = st["restocks"][-KEEP_RESTOCKS:]
    cleared = [h for h in st["hazards"] if not h["active"]]
    drop = {h["id"] for h in cleared[:max(0, len(cleared) - KEEP_HAZARDS)]}
    if drop:
        st["hazards"] = [h for h in st["hazards"] if h["id"] not in drop]


def _prune_shapes(st):
    closed = [r for r in st["routes"] if r["status"] != "active" and r.get("shape")]
    for r in closed[:-KEEP_SHAPES]:
        r["shape"] = []


# ---- routes and drivers ---------------------------------------------------------------------
def _close(st, route, truck, why, actor):
    """End a route: unvisited stops go back to the queue, leftover cargo back into stock, the truck
    becomes free. Returns the outcome the agent learns from."""
    now = _now()
    incs = {i["id"]: i for i in st["incidents"]}
    for s in route["stops"]:
        if s["status"] == "pending":
            s.update(status="skipped", at=now, note=why)
            inc = incs.get(s["incident_id"])
            if inc:
                inc["assigned"] = max(0, inc["assigned"] - s["qty"])
                inc["qty"] += s["qty"]
                inc["note"] = f"{route['id']}: not reached ({why}); back in queue"
                _set_status(inc)
    stock = _find(st["depots"], "id", route["depot_id"])["stock"]
    for s in route["stops"]:
        stock[s["item"]] = stock.get(s["item"], 0) + s["qty"] - s["delivered_qty"]
    route.update(status="done", closed_at=now)
    truck.update(status="idle", route_id=None)
    if any(i["qty"] > 0 and not i["closed"] for i in st["incidents"]):
        _dirty(st, f"{truck['id']} is free again")
    _log(st, actor, f"{route['id']} closed ({why}): "
                    f"{sum(s['status'] == 'delivered' for s in route['stops'])}/{len(route['stops'])} stops delivered")
    return {"route": route["id"], "strategy": route["strategy"],
            "stops": [{"zone": s["zone"], "urgency": incs[s["incident_id"]]["urgency"] if s["incident_id"] in incs else 3,
                       "qty": s["qty"], "delivered_qty": s["delivered_qty"], "status": s["status"], "note": s["note"],
                       "eta_raw": s["eta_raw"], "actual_min": round(((s["at"] or now) - route["created_at"]) / 60, 1)}
                      for s in route["stops"]]}


def _learn(outcome):
    try:
        return agent.record_field_route(outcome)
    except Exception as e:  # the route is closed either way; report that this outcome was not learned
        return {"error": f"Could not record field outcome ({str(e)[:60]})"}


def _by_token(st, token):
    return next((t for t in st["trucks"] if _same(t["token"], token)), None)


def driver_view(token, max_age=0):
    st = load(max_age)
    t = _by_token(st, token)
    if not t:
        return None
    route = _find(st["routes"], "id", t["route_id"]) if t["route_id"] else None
    depot = _find(st["depots"], "id", t["depot_id"])
    return {"version": st["version"], "truck": {k: t[k] for k in ("id", "capacity", "status", "depot_id")},
            "depot": {k: depot[k] for k in ("id", "name", "lat", "lng")}, "route": route,
            "hazards": [{k: v for k, v in h.items() if k != "reporters"} for h in _active_hazards(st)]}


def _late_report(st, route, stop, truck, outcome, qty, note):
    """A driver's report about a stop the server already gave up on (route recalled, stop cut off), sent while
    the phone had no signal. Its cargo is back in stock and its request back in the queue, so stock and
    quantities stay as they are. A reported delivery puts the request on hold, so no truck goes to people
    who may already be served, until a coordinator settles it (settle_late_report)."""
    late = route.setdefault("late_reports", [])
    entry = next((x for x in late if x["n"] == stop["n"]), None)
    if entry:  # the phone repeating itself
        return entry
    dq = (stop["qty"] if qty is None else max(0, min(stop["qty"], int(qty)))) if outcome == "delivered" else 0
    entry = {"n": stop["n"], "zone": stop["zone"], "item": stop["item"], "outcome": outcome, "qty": dq, "note": note,
             "at": _now()}
    late.append(entry)
    what = f"delivered {dq} {stop['item']}" if outcome == "delivered" else outcome
    inc = _find(st["incidents"], "id", stop["incident_id"])
    if inc and not inc["closed"]:
        inc["note"] = f"{truck['id']} reported {what} after {route['id']} gave up on this stop: check before sending another truck"
        if dq:
            inc["hold"] = {"route": route["id"], "n": stop["n"], "truck": truck["id"], "qty": dq, "at": entry["at"]}
    _log(st, f"driver {truck['id']}", f"Late report for {route['id']} stop {stop['n']} ({stop['zone']}): {what}")
    return entry


def settle_late_report(incident_id, delivered, actor="console"):
    """A coordinator decides about a request on hold. delivered: the driver's report is right, so the units
    count as delivered and leave stock. Otherwise the request goes back to waiting for a truck. Units
    already out on another truck are not touched: recall that route if it is no longer needed."""
    def upd(st):
        inc = _find(st["incidents"], "id", incident_id)
        hold = inc.get("hold") if inc else None
        if not hold:
            raise OpsError(f"{incident_id} has no late report to check.")
        inc["hold"] = None
        route = _find(st["routes"], "id", hold["route"])
        stop = next(s for s in route["stops"] if s["n"] == hold["n"])
        next(x for x in route["late_reports"] if x["n"] == hold["n"]).update(
            settled="delivered" if delivered else "not delivered", settled_at=_now())
        if not delivered:
            inc["note"] = f"{hold['truck']}'s late report not accepted; waiting for a truck"
            _dirty(st, f"{incident_id} is ready to send again")
            _log(st, actor, f"Late report for {incident_id} not accepted: back in the queue")
            return inc
        credit = min(hold["qty"], inc["qty"])
        inc["qty"] -= credit
        inc["delivered"] += credit
        stop["delivered_qty"] += credit
        if route["status"] != "active":  # closing the route put this cargo back in stock; a route still out has not yet
            stock = _find(st["depots"], "id", route["depot_id"])["stock"]
            stock[stop["item"]] = max(0, stock.get(stop["item"], 0) - credit)
        if inc["qty"] == 0 and inc["assigned"] == 0 and not inc["delivered_at"]:
            inc["delivered_at"] = _now()
        _set_status(inc)
        inc["note"] = f"{credit} delivered by {hold['truck']} (late report accepted)"
        _log(st, actor, f"Late report for {incident_id} accepted: {credit} {stop['item']} delivered by {hold['truck']}")
        return inc
    return _update(upd)


def place_incident(incident_id, lat, lng, zone="", actor="console"):
    """A coordinator gives a request with no known place its location, so it can be dispatched."""
    zone = str(zone or "").strip()[:60]
    if not _in_chennai(lat, lng):
        raise OpsError("That place is outside the Chennai operation area.")

    def upd(st):
        inc = _find(st["incidents"], "id", incident_id)
        if not inc or inc["located_by"] != "guess" or inc["closed"]:
            raise OpsError(f"{incident_id} is not waiting for a place.")
        area = zone or min(ZONES, key=lambda z: _km((lat, lng), (z[1], z[2])))[0]
        inc.update(lat=lat, lng=lng, zone=area, located_by="coordinator", note="", placed_at=_now())
        _dirty(st, f"{incident_id} now has a place: {area}")
        _log(st, actor, f"Set the place of {incident_id}: {area}")
        return inc
    return _update(upd)


def driver_update(token, stop_n, outcome, qty=None, note="", coords=None, route_id=None):
    """A driver reports what happened at one stop. Closing the last stop closes the route.

    route_id is the route the driver was looking at. Updates wait on the phone while there is no signal, and
    stop numbers repeat on every route, so without it a late update could land on the truck's next route."""
    if outcome not in OUTCOMES:
        raise OpsError(f"Outcome must be one of {', '.join(OUTCOMES)}.")
    note = str(note or "")[:120]

    def upd(st):
        t = _by_token(st, token)
        wanted = (route_id or t["route_id"]) if t else None
        route = _find(st["routes"], "id", wanted) if wanted else None
        if not route or route["truck_id"] != t["id"]:
            raise OpsError("This truck has no active route.")
        stop = next((s for s in route["stops"] if s["n"] == stop_n), None)
        if stop and stop["status"] in GAVE_UP:
            return {"stop": stop, "closed": None, "hazard": None, "late": _late_report(st, route, stop, t, outcome, qty, note)}
        if not stop or stop["status"] != "pending":
            raise OpsError("That stop is already recorded.")
        inc = _find(st["incidents"], "id", stop["incident_id"])
        now = _now()
        gps = coords if coords and _in_chennai(*coords) else None
        # where the truck is: rerouting starts here. Without GPS an older fix is out of date: the stop itself is nearer
        route["last_pos"] = [round(gps[0], 5), round(gps[1], 5)] if gps else None
        hazard = None
        if outcome == "delivered":
            dq = stop["qty"] if qty is None else max(0, min(stop["qty"], int(qty)))
            stop.update(status="delivered", delivered_qty=dq, at=now, note=note)
            if inc:
                inc["assigned"] = max(0, inc["assigned"] - stop["qty"])
                inc["delivered"] += dq
                inc["qty"] += stop["qty"] - dq  # a short delivery leaves the rest in the queue
                inc["note"] = f"{route['id']}: {dq} delivered by {t['id']}" + \
                              (f", {stop['qty'] - dq} still needed" if dq < stop["qty"] else "")
        else:
            stop.update(status=outcome, at=now, note=note)
            if inc:
                inc["assigned"] = max(0, inc["assigned"] - stop["qty"])
                inc["qty"] += stop["qty"]
                inc["note"] = f"{route['id']}: {'road blocked' if outcome == 'blocked' else 'delivery failed'}" \
                              f"{': ' + note if note else ''}; back in queue"
            if outcome == "blocked":  # the blockage is where the driver is, else on the way to the stop
                lat, lng = gps or _midpoint(_last_reached(st, route), (stop["lat"], stop["lng"]))
                hazard = _add_hazard(st, f"Road blocked: {note or 'reported by driver'} ({t['id']})", lat, lng,
                                     BLOCKED_RADIUS_KM, "driver")
                _log(st, f"driver {t['id']}", f"Reported {hazard['id']} near {stop['zone']}")
            _dirty(st, f"{t['id']} stop {stop['n']} {stop['zone']}: {outcome}")
        if inc:
            if inc["qty"] == 0 and inc["assigned"] == 0 and not inc["delivered_at"]:
                inc["delivered_at"] = now
            _set_status(inc)
        _log(st, f"driver {t['id']}", f"{route['id']} stop {stop['n']} ({stop['zone']}): {outcome}")
        closed = None
        if all(s["status"] != "pending" for s in route["stops"]):
            closed = _close(st, route, t, "all stops done", f"driver {t['id']}")
        return {"stop": stop, "closed": closed, "hazard": hazard["id"] if hazard else None, "late": None}
    out = _update(upd)
    out["learned"] = _learn(out["closed"]) if out["closed"] else None
    return out


def _last_reached(st, route):
    """The last place the truck is known to have been: its latest recorded stop, else the depot."""
    reached = [s for s in route["stops"] if s["status"] in ("delivered", "failed") and s["at"]]
    if reached:
        s = max(reached, key=lambda s: (s["at"], s["n"]))
        return s["lat"], s["lng"]
    d = _find(st["depots"], "id", route["depot_id"])
    return d["lat"], d["lng"]


def _midpoint(a, b):
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2


# ---- rerouting trucks already on the road -----------------------------------------------------------
def _inside(p, hazards):
    return any(_km(p, (h["lat"], h["lng"])) <= h["radius_km"] for h in hazards)


def _origin(st, route, hazards):
    """Where the truck drives on from: its last GPS position, else its last stop, else the depot. A point
    inside an avoided area is passed over: the router cannot start there, and the truck has to turn back
    out of it anyway."""
    options = ([tuple(route["last_pos"])] if route.get("last_pos") else []) + [_last_reached(st, route)]
    return next((p for p in options if not _inside(p, hazards)), options[-1])


def _crosses(route, origin, pending, h):
    """Does the rest of this route pass through hazard h? "stop" when h covers a stop itself: no road can
    avoid that, so the driver is warned instead."""
    centre = (h["lat"], h["lng"])
    if any(_km((s["lat"], s["lng"]), centre) <= h["radius_km"] for s in pending):
        return "stop"
    reach = h["radius_km"] + REROUTE_MARGIN_KM
    shape = route.get("shape") or []
    pts = [origin] + [(s["lat"], s["lng"]) for s in pending]
    if route["source"] == "road" and len(shape) > 1:
        i = min(range(len(shape)), key=lambda k: _km(origin, shape[k]))  # only the part still ahead
        pts = shape[i:] if i < len(shape) - 1 else shape[-2:]
    return any(_segment_hits(a, b, {**h, "radius_km": reach}) for a, b in zip(pts, pts[1:]))


def _replan(origin, pending, hazards):
    """A road route from the truck through its remaining stops around every hazard. Stops no road reaches
    any more are dropped. {"route", "keep", "drop"}, or {"error"} when the router cannot answer."""
    def go(stops):
        return roads.route([origin] + [(s["lat"], s["lng"]) for s in stops], hazards)
    try:
        r = go(pending)
        return {"route": r, "keep": pending, "drop": []} if r else {"error": NO_ROUTER}
    except roads.NoRoute:
        pass
    except Exception as e:
        return {"error": str(e)[:70]}
    keep, drop = [], []
    try:
        for s in pending:  # which stops are cut off?
            try:
                go([s])
                keep.append(s)
            except roads.NoRoute:
                drop.append(s)
        return {"route": go(keep) if keep else None, "keep": keep, "drop": drop}
    except Exception as e:
        return {"error": str(e)[:70]}


def _commit_reroute(route_id, rev, pending_ns, plan, crossing, at_stop, actor):
    now = _now()

    def upd(st):
        route = _find(st["routes"], "id", route_id)
        if not route or route["status"] != "active" or route.get("rev", 1) != rev or \
                [s["n"] for s in route["stops"] if s["status"] == "pending"] != pending_ns:
            raise OpsError(f"{route_id} changed while a new route was computed; it keeps its current one")
        warn = f"{', '.join(at_stop)} reported at one of your stops: approach with care." if at_stop else None
        if not crossing:
            if route["warning"] == warn:
                return {"route": route_id, "changed": False, "warning": warn, "closed": None}
            route["warning"] = warn
            _log(st, actor, f"{route_id}: driver warned about {', '.join(at_stop)} at a stop")
            return {"route": route_id, "changed": False, "warning": warn, "closed": None}
        if "error" in plan:
            warn = f"{', '.join(crossing)} reported on your way and no new route could be computed: drive around it."
            if route["warning"] != warn:
                _log(st, actor, f"{route_id}: could not reroute around {', '.join(crossing)} ({plan['error']}); driver warned")
            route["warning"] = warn
            return {"route": route_id, "changed": False, "warning": route["warning"], "closed": None,
                    "heal": f"Reroute of {route_id} failed ({plan['error']}) -> driver warned, route unchanged"}
        pending = {s["n"]: s for s in route["stops"] if s["status"] == "pending"}
        km_before = round(sum(s["km"] for s in pending.values()), 1)
        incs = {i["id"]: i for i in st["incidents"]}
        dropped = [d["n"] for d in plan["drop"]]
        for n in dropped:
            s = pending[n]
            s.update(status="unreachable", at=now, note=f"no road around {', '.join(crossing)}")
            inc = incs.get(s["incident_id"])
            if inc:  # the cargo stays on the truck and goes back into stock when the route closes
                inc["assigned"] = max(0, inc["assigned"] - s["qty"])
                inc["qty"] += s["qty"]
                inc["note"] = f"{route_id}: no road around {', '.join(crossing)}; back in queue"
                _set_status(inc)
        r, elapsed = plan["route"], 0.0
        for k, (d, leg) in enumerate(zip(plan["keep"], r["legs"] if r else [])):
            elapsed += leg["minutes"] + (SERVICE_MIN if k else 0)
            s = pending[d["n"]]
            s.update(km=leg["km"], eta_raw=round((now - route["created_at"]) / 60 + elapsed, 1),
                     eta_at=now + round(elapsed * route["eta_factor"] * 60))
            s["eta_min"] = round((s["eta_at"] - route["created_at"]) / 60)
        km_after = r["km"] if r else 0.0
        if r:
            route.update(shape=r["shape"], source=r["source"])
        route["km"] = round(sum(s["km"] for s in route["stops"] if s["status"] != "unreachable"), 1)
        left = [s for s in route["stops"] if s["status"] == "pending"]
        if left:
            route["minutes"] = round((max(s["eta_at"] for s in left) - route["created_at"]) / 60)
        route["rev"] = rev + 1
        route["reroutes"] = (route.get("reroutes", []) + [{"at": now, "hazards": crossing, "km_before": km_before,
                                                           "km_after": km_after, "dropped": dropped}])[-10:]
        route["warning"] = warn
        _log(st, actor, f"Rerouted {route_id} around {', '.join(crossing)}: {km_before} -> {km_after} km left"
                        + (f"; stop(s) {', '.join(map(str, dropped))} cut off, back in queue" if dropped else ""))
        if dropped:
            _dirty(st, f"{route_id}: {len(dropped)} stop(s) cut off by {', '.join(crossing)}")
        closed = None
        if not left:
            closed = _close(st, route, _find(st["trucks"], "id", route["truck_id"]), "no road to the remaining stops", actor)
        return {"route": route_id, "changed": True, "km_before": km_before, "km_after": km_after,
                "dropped": dropped, "closed": closed}
    return _update(upd)


def _reroute_one(route_id, hazard_ids, actor, error):
    """Reroute one truck around the hazards if its way crosses them, on fresh data each try. error: why no new
    road can be computed for it (its driver is warned instead). None when nothing had to change."""
    for attempt in range(REROUTE_TRIES):
        st = load()
        route = _find(st["routes"], "id", route_id)
        pending = [s for s in route["stops"] if s["status"] == "pending"] if route and route["status"] == "active" else []
        if not pending:
            return None
        hazards = _routing_hazards(st)
        origin = _origin(st, route, hazards)
        hits = {h["id"]: _crosses(route, origin, pending, h) for h in hazards}
        crossing = [k for k, v in hits.items() if v is True and k in hazard_ids]
        at_stop = [k for k, v in hits.items() if v == "stop"]  # every one of them: a reroute must not drop an older warning
        if not crossing and not any(k in hazard_ids for k in at_stop):
            return None
        plan = ({"error": error} if error else _replan(origin, pending, hazards)) if crossing else {}
        try:
            res = _commit_reroute(route_id, route.get("rev", 1), [s["n"] for s in pending], plan, crossing, at_stop, actor)
            return {**res, "error": plan.get("error")}
        except OpsError:  # the driver recorded a stop meanwhile: the new route would start from the wrong place
            if attempt == REROUTE_TRIES - 1:
                raise


def reroute_affected(hazard_ids, actor="agent"):
    """After a road is confirmed blocked, every truck on the road whose remaining route crosses it gets a
    new road route around it, starting where it is; stops no road reaches any more go back to the queue.
    What could not be finished stays in reroute_pending for resume_reroutes.
    Returns {"rerouted": [per route], "heals": [...], "learned": [outcomes of routes that ended]}."""
    out = {"rerouted": [], "heals": [], "learned": []}
    if not hazard_ids:
        return out
    unfinished, down = False, None
    for route_id in [r["id"] for r in load()["routes"] if r["status"] == "active"]:
        error = down or ("too many trucks to reroute at once" if len(out["rerouted"]) >= MAX_REROUTES else None)
        try:
            res = _reroute_one(route_id, hazard_ids, actor, error)
        except Exception as e:  # the hazard is recorded either way; one truck's trouble must not stop the others
            out["heals"].append(f"Reroute of {route_id} not finished ({str(e)[:70]}) -> tried again in a minute")
            unfinished = True
            continue
        if not res:
            continue
        failed = res.pop("error")
        if failed and failed != NO_ROUTER:
            unfinished = True
            down = down or (None if error else failed)  # do not wait for the same dead router once per truck
        if res.get("heal"):
            out["heals"].append(res.pop("heal"))
        if res["closed"]:
            out["learned"].append(_learn(res["closed"]))
        out["rerouted"].append(res)

    def finish(st):
        todo = st.get("reroute_pending", {})
        for k in [k for k in hazard_ids if k in todo]:
            todo[k] = {"at": _now(), "tries": todo[k]["tries"] + 1}
            if not unfinished or todo[k]["tries"] >= RESUME_TRIES:
                del todo[k]
    if any(k in load().get("reroute_pending", {}) for k in hazard_ids):
        _update(finish)
    return out


def resume_reroutes(st):
    """Finish rerouting that an earlier request left undone. Called from drivers' polls and the agent's tick with
    the state they just read; the claim keeps two of them from doing the same work."""
    due = [k for k, v in st.get("reroute_pending", {}).items() if _now() - v["at"] >= RESUME_AFTER_S]
    if not due:
        return None

    def claim(st):
        mine = [k for k in due if _now() - st.get("reroute_pending", {}).get(k, {"at": _now()})["at"] >= RESUME_AFTER_S]
        for k in mine:
            st["reroute_pending"][k]["at"] = _now()
        return mine
    return reroute_affected(_update(claim))


def recall_route(route_id, actor="console"):
    """A coordinator ends a route early (truck broke down, driver unreachable)."""
    def rec(st):
        route = _find(st["routes"], "id", route_id)
        if not route or route["status"] != "active":
            raise OpsError(f"{route_id} is not an active route.")
        return _close(st, route, _find(st["trucks"], "id", route["truck_id"]), "recalled by coordinator", actor)
    outcome = _update(rec)
    return {"closed": outcome, "learned": _learn(outcome)}


# ---- resources -------------------------------------------------------------------------------------
def _capacity(capacity):
    try:
        capacity = int(capacity)
    except (TypeError, ValueError):
        capacity = 0
    if not 20 <= capacity <= 2000:
        raise OpsError("Truck capacity must be between 20 and 2000 units.")
    return capacity


def add_depot(name, lat, lng, actor="console"):
    name = str(name).strip()[:40]
    if not name or not _in_chennai(lat, lng):
        raise OpsError("A depot needs a name and a location inside the Chennai operation area.")

    def add(st):
        n = max([int(d["id"][1:]) for d in st["depots"] if d["id"][1:].isdigit()] + [0]) + 1
        d = {"id": f"D{n}", "name": name, "lat": lat, "lng": lng, "stock": {it: 0 for it in ITEMS}}
        st["depots"].append(d)
        _log(st, actor, f"Opened depot {d['id']} {name}")
        return d
    return _update(add)


def add_truck(depot_id, capacity, actor="console"):
    capacity = _capacity(capacity)

    def add(st):
        if not _find(st["depots"], "id", depot_id):
            raise OpsError(f"No depot {depot_id}.")
        n = sum(t["depot_id"] == depot_id for t in st["trucks"]) + 1
        while _find(st["trucks"], "id", f"{depot_id}-T{n}"):
            n += 1
        t = _new_truck(f"{depot_id}-T{n}", depot_id, capacity)
        st["trucks"].append(t)
        _more_to_send_with(st, f"truck {t['id']} was added")
        _log(st, actor, f"Added truck {t['id']} ({capacity} units)")
        return t
    return _update(add)


def set_truck(truck_id, capacity=None, in_service=None, actor="console"):
    capacity = None if capacity is None else _capacity(capacity)

    def upd(st):
        t = _find(st["trucks"], "id", truck_id)
        if not t:
            raise OpsError(f"No truck {truck_id}.")
        if capacity is not None:
            t["capacity"] = capacity
        if in_service is not None:
            if t["status"] == "on_route":
                raise OpsError(f"{truck_id} is on a route; recall it first.")
            t["status"] = "idle" if in_service else "out_of_service"
            if in_service:
                _more_to_send_with(st, f"{truck_id} is back in service")
        _log(st, actor, f"Updated truck {truck_id}: {t['capacity']} units, {t['status'].replace('_', ' ')}")
        return t
    return _update(upd)


def restock(depot_id, item, qty, note="", actor="console"):
    try:
        qty = int(qty)
    except (TypeError, ValueError):
        qty = 0
    if item not in ITEMS or not 1 <= qty <= 100_000:
        raise OpsError(f"Restock needs an item ({', '.join(ITEMS)}) and a quantity between 1 and 100000.")

    def add(st):
        d = _find(st["depots"], "id", depot_id)
        if not d:
            raise OpsError(f"No depot {depot_id}.")
        d["stock"][item] = d["stock"].get(item, 0) + qty
        _more_to_send_with(st, f"{depot_id} got {qty} {item}")
        st["restocks"] = (st["restocks"] + [{"at": _now(), "depot_id": depot_id, "item": item, "qty": qty,
                                             "note": str(note)[:80], "by": actor or "console"}])[-200:]
        _log(st, actor, f"Restocked {depot_id}: +{qty} {item}" + (f" ({note})" if note else ""))
        return d
    return _update(add)


def confirm_hazard(hazard_id, actor="console"):
    """A coordinator confirms a reported hazard: from now on routes avoid it (main reroutes trucks)."""
    def upd(st):
        h = _find(st["hazards"], "id", hazard_id)
        if not h or not h["active"] or h.get("verified", True):
            raise OpsError(f"{hazard_id} is not an unconfirmed hazard.")
        h["verified"] = True
        _needs_reroute(st, hazard_id)
        _log(st, actor, f"Confirmed {hazard_id} ({h['label']}): routes now avoid it")
        return h
    return _update(upd)


def clear_hazard(hazard_id, actor="console"):
    def upd(st):
        h = _find(st["hazards"], "id", hazard_id)
        if not h or not h["active"]:
            raise OpsError(f"{hazard_id} is not an active hazard.")
        h["active"] = False
        for r in st["routes"]:
            named = set(re.findall(r"\bH\d+\b", r.get("warning") or ""))
            if named and all(not x["active"] for x in st["hazards"] if x["id"] in named):
                r["warning"] = None  # nothing it warned about is left
        _log(st, actor, f"Cleared {hazard_id} ({h['label']}): road reopened")
        return h
    return _update(upd)


def close_incident(incident_id, reason="", actor="console"):
    """A coordinator closes a request that needs no delivery (resolved locally, false report)."""
    reason = str(reason or "")[:80]

    def upd(st):
        inc = _find(st["incidents"], "id", incident_id)
        if not inc or inc["status"] in ("closed", "delivered"):
            raise OpsError(f"{incident_id} is not open.")
        if inc["assigned"]:
            raise OpsError(f"{incident_id} is on a truck; record or recall that route first.")
        inc.update(closed=True, closed_at=_now(), qty=0, hold=None, note=f"closed: {reason or 'by coordinator'}")
        _set_status(inc)
        _log(st, actor, f"Closed {incident_id}: {reason or 'no reason given'}")
        return inc
    return _update(upd)


# ---- views -------------------------------------------------------------------------------------
def _coarse(p):
    return round(p, 3)  # about 100 m: the area on the map, not a family's doorstep


def view(st, coordinator):
    """The operation as a client may see it. Tracking links and client hashes never; for the public also no
    driver links, no reporters' or drivers' words, positions rounded to ~100 m and coordinators' email
    addresses hidden."""
    out = copy.deepcopy(st)
    out["reports"] = [{k: r[k] for k in ("at", "source", "incidents")} for r in out["reports"][-50:]]
    out.pop("client_salt", None)
    out.pop("reroute_pending", None)
    for h in out["hazards"]:
        h.pop("reporters", None)
    if coordinator:
        return out
    for t in out["trucks"]:
        t.pop("token", None)
    for i in out["incidents"]:
        i.update(lat=_coarse(i["lat"]), lng=_coarse(i["lng"]), summary="", evidence="", note="")
    for r in out["routes"]:
        r["last_pos"] = None
        r["shape"] = [[_coarse(a), _coarse(b)] for a, b in r["shape"]]
        for s in r["stops"]:
            s.update(lat=_coarse(s["lat"]), lng=_coarse(s["lng"]), note="")
        for x in r.get("late_reports", []):
            x["note"] = ""
    for rows in ("log", "waves", "restocks", "proposals"):
        for x in out.get(rows, []):
            if "@" in str(x.get("by") or ""):
                x["by"] = "coordinator"
    for p in out.get("proposals", []):
        p.update(info={"blocked": [], "no_truck": [], "stockout": []}, heals=[])
        for plan in p.get("plans", []):
            plan["shape"] = [[_coarse(a), _coarse(b)] for a, b in plan.get("shape", [])]
            for s in plan["stops"]:
                s.update(lat=_coarse(s["lat"]), lng=_coarse(s["lng"]))
    return out


def summary(st):
    now = _now()
    waiting = [i for i in st["incidents"] if i["qty"] > 0 and not i["closed"]]
    arc = st.get("archive", ARCHIVE)
    return {"waiting": len(waiting), "en_route": sum(i["assigned"] > 0 for i in st["incidents"]),
            "delivered": arc["delivered"] + sum(i["status"] == "delivered" for i in st["incidents"]),
            "units_delivered": arc["units_delivered"] + sum(i["delivered"] for i in st["incidents"]),
            "hazards": len(_active_hazards(st)), "unconfirmed_hazards": len(_active_hazards(st)) - len(_routing_hazards(st)),
            "waves": arc["waves"] + len(st["waves"]),
            "trucks_out": sum(t["status"] == "on_route" for t in st["trucks"]),
            "trucks_free": sum(t["status"] == "idle" for t in st["trucks"]),
            "longest_wait_min": max([(now - i["reported_at"]) // 60 for i in waiting] or [0])}


def stock_forecast(st):
    """When each item runs out at the current pace: stock across all depots divided by the units requested per
    hour over the last FORECAST_WINDOW_H hours (or since the operation started, if that is shorter). Items with
    no recent demand are left out. Sorted soonest first; hours_left is None when stock is already 0."""
    now = _now()
    hours = max(0.25, min(FORECAST_WINDOW_H, (now - st["started"]) / 3600))
    demand = {}
    for i in st["incidents"]:
        if now - i["reported_at"] <= FORECAST_WINDOW_H * 3600:
            demand[i["item"]] = demand.get(i["item"], 0) + i["requested"]
    out = []
    for item in ITEMS:
        stock = sum(d["stock"].get(item, 0) for d in st["depots"])
        rate = demand.get(item, 0) / hours
        if rate > 0:
            out.append({"item": item, "stock": stock, "units_per_hour": round(rate, 1),
                        "hours_left": round(stock / rate, 1) if stock else 0.0})
    return sorted(out, key=lambda f: f["hours_left"])


def metrics(st):
    """Counts only, safe to show anyone: no places, people or links."""
    return {"summary": summary(st), "forecast": stock_forecast(st), "depots": len(st["depots"]),
            "trucks": len(st["trucks"]), "incidents_kept": len(st["incidents"]), "archive": st["archive"],
            "autopilot": st["autopilot"]["mode"], "gemini_budget": agent.budget_status()}


def _cell(v):
    """A CSV cell that a spreadsheet will not run as a formula."""
    v = "" if v is None else str(v)
    return "'" + v if v[:1] in ("=", "+", "-", "@", "\t", "\r") else v


def export_csv(st):
    """One row per stop of every route kept in the operation, for after-action review."""
    import csv
    import io
    buf = io.StringIO()
    w = csv.writer(buf)
    cols = ["route", "wave", "truck", "depot", "strategy", "route_status", "stop", "zone", "item", "qty",
            "delivered_qty", "stop_status", "eta_min", "minutes_after_dispatch", "note"]
    w.writerow(cols)
    for r in st["routes"]:
        for s in r["stops"]:
            mins = round((s["at"] - r["created_at"]) / 60, 1) if s.get("at") else ""
            w.writerow([_cell(x) for x in (r["id"], r["wave"], r["truck_id"], r["depot_id"], r["strategy"], r["status"],
                                           s["n"], s["zone"], s["item"], s["qty"], s["delivered_qty"], s["status"],
                                           s["eta_min"], mins, s["note"])])
    return buf.getvalue()


def export_json(st):
    """The operation without links or tokens: figures, requests, stops, hazards and the forecast."""
    keep = ("id", "zone", "item", "requested", "qty", "assigned", "delivered", "urgency", "status", "reports",
            "reported_at", "delivered_at", "source", "closed")
    return {"exported_at": _now(), "summary": summary(st), "archive": st["archive"], "forecast": stock_forecast(st),
            "incidents": [{k: i.get(k) for k in keep} for i in st["incidents"]],
            "routes": [{"id": r["id"], "wave": r["wave"], "truck": r["truck_id"], "depot": r["depot_id"],
                        "strategy": r["strategy"], "status": r["status"], "created_at": r["created_at"],
                        "closed_at": r.get("closed_at"),
                        "stops": [{k: s.get(k) for k in ("n", "incident_id", "zone", "item", "qty", "delivered_qty",
                                                         "status", "eta_min", "at", "note")} for s in r["stops"]]}
                       for r in st["routes"]],
            "hazards": [{k: h.get(k) for k in ("id", "label", "active", "verified", "source", "reported_at")}
                        for h in st["hazards"]]}


# ---- situation report --------------------------------------------------------------
def _ist(ts):
    return time.strftime("%d %b %Y %H:%M IST", time.gmtime(ts + 19800))


def _sitrep_data(st):
    now = _now()
    areas = {}
    for i in st["incidents"]:
        a = areas.setdefault(i["zone"], {"zone": i["zone"], "waiting": [], "on_trucks": 0, "delivered_units": 0})
        if i["qty"] > 0 and not i["closed"]:
            a["waiting"].append({"item": i["item"], "qty": i["qty"], "urgency": i["urgency"],
                                 "waiting_min": (now - i["reported_at"]) // 60, "note": i["note"]})
        a["on_trucks"] += i["assigned"]
        a["delivered_units"] += i["delivered"]
    active = [{"route": r["id"], "truck": r["truck_id"], "minutes_out": (now - r["created_at"]) // 60,
               "stops_left": sum(s["status"] == "pending" for s in r["stops"])}
              for r in st["routes"] if r["status"] == "active"]
    return {"time": _ist(now), "operation_started": _ist(st["started"]), "figures": summary(st),
            "areas": list(areas.values()), "hazards": [h["label"] for h in _active_hazards(st)],
            "active_routes": active, "stock": {d["name"]: d["stock"] for d in st["depots"]},
            "stock_forecast": stock_forecast(st),
            "recent_waves": st["waves"][-3:]}


SITREP_PROMPT = """You are the duty officer of a Chennai flood-relief operation. Write a situation report for the
coordinator using ONLY the data below. Be specific (areas, items, quantities, minutes) and brief.
Return ONLY JSON: {"headline": "<one line>", "overview": "<2-3 sentences>",
"priorities": ["<most urgent unmet needs, max 5>"], "blocked_roads": ["..."],
"actions": ["<concrete next steps, max 5>"]}
Data: """


def _rule_sitrep(data):
    f = data["figures"]
    waiting = sorted(((a["zone"], w) for a in data["areas"] for w in a["waiting"]),
                     key=lambda x: (-x[1]["urgency"], -x[1]["waiting_min"]))
    low = [(depot, item, qty) for depot, items in data["stock"].items() for item, qty in items.items() if qty < LOW_STOCK]
    actions = []
    if waiting:
        actions.append(f"Dispatch a wave for the {len(waiting)} waiting request(s), most urgent first."
                       + ("" if f["trucks_free"] else " No truck is free: recall a route or add a truck."))
    late = [r for r in data["active_routes"] if r["minutes_out"] > 120]
    actions += [f"Check on {r['truck']} ({r['route']}): out {r['minutes_out']} min with {r['stops_left']} stop(s) left."
                for r in late[:2]]
    actions += [f"Restock {item} at {depot}." for depot, item, _ in low[:2]]
    if data["hazards"]:
        actions.append(f"Verify reported hazards and clear any that reopened: {', '.join(data['hazards'][:3])}.")
    return {"headline": f"{f['waiting']} request(s) waiting, {f['en_route']} on trucks, {f['units_delivered']} units delivered",
            "overview": (f"Operation running since {data['operation_started']} with {f['waves']} dispatch wave(s). "
                         f"{f['trucks_out']} truck(s) out, {f['trucks_free']} free. Longest current wait is "
                         f"{f['longest_wait_min']} min. {f['hazards']} active road hazard(s)."),
            "priorities": [f"{z}: {w['qty']} {w['item']}, urgency {w['urgency']}, waiting {w['waiting_min']} min"
                           for z, w in waiting[:5]],
            "blocked_roads": data["hazards"][:8],
            "stock_alerts": [f"{depot}: {item} at {qty} units" for depot, item, qty in low[:6]],
            "actions": actions[:5] or ["No action needed."]}


def _clean(out, fallback):
    def lst(v, n):
        return [str(x)[:200] for x in v][:n] if isinstance(v, list) else []
    return {"headline": str(out.get("headline") or fallback["headline"])[:160],
            "overview": str(out.get("overview") or fallback["overview"])[:600],
            "priorities": lst(out.get("priorities"), 5), "blocked_roads": lst(out.get("blocked_roads"), 8),
            "stock_alerts": lst(out.get("stock_alerts"), 6), "actions": lst(out.get("actions"), 5)}


def render(rep, data, generated_by):
    lines = [f"SITUATION REPORT - ReliefRoute - {data['time']}", "", rep["headline"], "", "Overview", rep["overview"]]
    for title, key in (("Priorities", "priorities"), ("Blocked roads", "blocked_roads"),
                       ("Stock alerts", "stock_alerts"), ("Recommended actions", "actions")):
        lines += ["", title] + ([f"- {x}" for x in rep[key]] or ["- none"])
    f = data["figures"]
    lines += ["", f"Figures: {f['waiting']} waiting, {f['en_route']} on trucks, {f['delivered']} delivered, "
                  f"{f['units_delivered']} units delivered, {f['hazards']} active hazards, {f['waves']} waves, "
                  f"{f['trucks_out']} trucks out.",
              f"Generated by {'Gemini' if generated_by == 'gemini' else 'rule-based fallback'} from live operations data."]
    return "\n".join(lines)


def sitrep():
    heals = []
    data = _sitrep_data(load())
    fallback, rep, by = _rule_sitrep(data), None, "rules"
    if agent.llm_available():
        try:
            # stock thresholds are exact facts, not judgement: they always come from the rule, and Gemini
            # does not see raw stock (it tended to list healthy depots as alerts)
            facts = {k: v for k, v in data.items() if k != "stock"}
            rep, by = _clean(agent.gemini_json([SITREP_PROMPT + json.dumps(facts)], heals), fallback), "gemini"
            rep["stock_alerts"] = fallback["stock_alerts"]
        except Exception as e:
            heals.append(f"Situation report via Gemini failed ({str(e)[:60]}) -> rule-based report")
    rep = rep or fallback
    return {"generated_by": by, "report": rep, "text": render(rep, data, by), "heals": heals, "data": data}

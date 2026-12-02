"""The drill: the whole operation loop in one request, on a sandbox, for anyone to watch.

It runs the same code as a live operation (reports, duplicate merging, autopilot, road routes, rerouting,
drivers, learning) on documents that exist only in this request's memory (store.sandbox), with a clock that
jumps ahead between steps. Nothing real is read or changed, and no AI quota is used: the field reports are
prepared as Gemini would return them. What happens after them is not scripted: the texts describe the result.

run() returns frames; the console plays them on its map.
"""
import agent
import autopilot
import ops
import store

WHO = "drill coordinator"


def _need(zone, item, qty, urgency):
    return agent._clean_need({"zone": zone, "item": item, "qty": qty, "urgency": urgency})


def _hazard_spot(route, depot):
    """A point on the truck's way, as far as possible from its depot and stops, so that a detour makes sense."""
    ends = [(depot["lat"], depot["lng"])] + [(s["lat"], s["lng"]) for s in route["stops"]]
    shape = [tuple(p) for p in route["shape"]]
    points = [(a[0] + (b[0] - a[0]) * k / 8, a[1] + (b[1] - a[1]) * k / 8) for a, b in zip(shape, shape[1:]) for k in range(8)]
    return max(points, key=lambda p: min(ops._km(p, e) for e in ends))


def run():
    with store.sandbox():
        skew = ops._skew.set(0)
        try:
            return {"frames": _play()}
        finally:
            ops._skew.reset(skew)


def _play():
    frames = []

    def later(minutes):
        ops._skew.set(ops._skew.get() + minutes * 60)

    def show(title, text):
        st, mem = ops.load(), agent.load_memory()
        view = ops.view(st, True)
        for t in view["trucks"]:
            t.pop("token")
        frames.append({"title": title, "text": text, "at": ops._now(), "ops": view, "summary": ops.summary(st),
                       "memory": {**mem, "live_choice": agent.choose_live_strategy(mem)}})

    def routes():
        return [r for r in ops.load()["routes"] if r["status"] == "active"]

    def drive(route, outcome, note="", qty=None):
        token = next(t["token"] for t in ops.load()["trucks"] if t["id"] == route["truck_id"])
        stop = next(s for s in route["stops"] if s["status"] == "pending")
        wait = max(0, ops._eta_at(route, stop) - ops._now()) // 60
        later(wait + 4)  # drivers run a little behind the estimate, which the agent learns
        return stop, ops.driver_update(token, stop["n"], outcome, qty, note, (stop["lat"], stop["lng"]), route["id"])

    ops.reset(actor=WHO)
    autopilot.configure("propose", actor=WHO)
    show("The operation starts", "Three depots, six trucks, no requests. The autopilot is set to Propose.")

    ops.add_report({"summary": "Adyar: water for 120 people, urgent", "hazards": [],
                    "needs": [_need("Adyar", "water", 120, 5)]}, "phone", (13.0035, 80.2540), client="a")
    ops.add_report({"summary": "Ennore camp: food for 80", "hazards": [], "needs": [_need("Ennore", "food", 80, 4)]},
                   "phone", client="b")
    ops.add_report({"summary": "Royapuram: blankets for 60", "hazards": [], "needs": [_need("Royapuram", "blankets", 60, 2)]},
                   "phone", client="c")
    show("Reports come in", "Three phones report. Each need becomes a request with a place, an amount and an urgency.")

    later(2)
    out = ops.add_report({"summary": "Adyar needs water, 150 people", "hazards": [],
                          "needs": [_need("Adyar", "water", 150, 5)]}, "phone", client="d")
    if out["merged"]:
        show("The same need again", "A second caller asks for water in Adyar. It is merged: one request for 150, not two trucks.")

    t = autopilot.tick()
    if not t.get("proposal"):
        show("No proposal", f"The agent did not plan: {t['why']}.")
        return frames
    p = t["proposal"]
    show("The agent proposes a wave", f"Why now: {p['trigger']}. It planned {p['routes']} route(s) with {p['units']} units. "
                                      f"{p['strategy_why']} Nothing moves until a person approves.")

    later(1)
    autopilot.approve(p["id"], WHO)
    on_road = any(r["source"] == "road" for r in routes())
    show("Approved: trucks leave", f"{len(routes())} truck(s) are on the way, " +
         ("on real roads from OpenStreetMap." if on_road else "on straight-line estimates: the road router did not answer."))

    later(5)
    target = max(routes(), key=lambda r: r["km"])
    lat, lng = _hazard_spot(target, ops._find(ops.load()["depots"], "id", target["depot_id"]))
    flood = {"summary": "Road under water", "needs": [], "hazards": [{"label": "Road under water", "lat": lat, "lng": lng}]}
    ops.add_report(flood, "phone", client="e")
    show("A flooded road is reported", f"It lies on {target['truck_id']}'s way. One report is not enough to close a road, "
                                       "so it is shown as unconfirmed.")

    later(2)
    confirmed = ops.add_report(flood, "phone", client="f")["confirmed"]
    changed = ops.reroute_affected(confirmed)["rerouted"]
    moved = next((x for x in changed if x["changed"]), None)
    if moved and moved["dropped"]:
        text = f"{moved['route']} cannot reach stop(s) {', '.join(map(str, moved['dropped']))} any more: back in the queue."
    elif moved:
        text = f"{moved['route']} is rerouted from where it is: {moved['km_before']} km left became {moved['km_after']} km."
    elif changed:
        text = "No new road could be computed, so the driver is warned to go around it."
    else:
        text = "No truck on the road has to change its way."
    show("A second source confirms it", "Now every route avoids it. " + text)

    failed = False
    while routes():
        route = min(routes(), key=lambda r: ops._eta_at(r, next(s for s in r["stops"] if s["status"] == "pending")))
        if not failed and sum(s["status"] == "pending" for r in routes() for s in r["stops"]) == 1:
            failed = True  # the last stop of the wave meets a problem
            stop, _ = drive(route, "failed", "camp moved to the school")
            show("A delivery fails", f"{route['truck_id']} finds nobody in {stop['zone']}: the camp moved. The request goes "
                                     "back to the queue, the cargo back to stock, and the agent keeps a lesson.")
        else:
            stop, _ = drive(route, "delivered")
            show("Delivered", f"{route['truck_id']} hands over {stop['qty']} {stop['item']} in {stop['zone']}. The result "
                              "scores the strategy and corrects future arrival times.")

    later(3)
    t = autopilot.tick()
    if t.get("proposal"):
        p = t["proposal"]
        show("The agent plans again by itself", f"Why now: {p['trigger']}. {p['strategy_why']}")
        autopilot.approve(p["id"], WHO)
        while routes():
            drive(routes()[0], "delivered")
    s, mem = ops.summary(ops.load()), agent.load_memory()
    show("End of the drill", f"{s['units_delivered']} units delivered in {s['waves']} waves, {s['waiting']} request(s) waiting. "
                             f"The agent learned {len(mem['field']['lessons'])} lesson(s) and multiplies router times by "
                             f"{mem['eta_factor']:.2f}. The real operation was not touched.")
    return frames

# ReliefRoute

ReliefRoute is a flood-relief logistics agent for Chennai. It takes a field report (typed text, a photo, or a voice note, in English, Tamil, Tanglish or Hindi) and handles the rest:
- it works out who needs what and how urgently
- it assigns supplies from depots and loads them onto trucks with capacity limits and multi-stop routes
- it detects when a route fails mid-delivery and replans
- it scores the outcome and learns from it before the next run, including a dispatch policy trained with reinforcement learning (PyTorch) in an OpenEnv environment

Live operations run the real loop:
1. Field workers report from a phone page, and duplicate reports of the same need are merged.
2. The coordinator dispatches waves. The agent plans them on real road distances (OpenStreetMap) that go around every reported flood.
3. Each driver gets their route on their phone and marks every stop delivered, failed or road blocked.
4. What drivers report flows back: blocked roads become hazards that later routes avoid, undelivered relief returns to the queue, and the agent learns its real ETA error.
5. Reporters follow their request on a tracking link.

Built for the Agent Wars challenge at GDG DevFest 2026.

| | |
|---|---|
| Live app (coordinator console) | https://reliefroute.vercel.app |
| Field reporter (phone page) | https://reliefroute.vercel.app/report |
| Driver and tracking pages | `/driver/<truck link>` and `/track/<report link>`: secret links handed out by the app |
| MCP endpoint | https://reliefroute.vercel.app/mcp |
| Health check | https://reliefroute.vercel.app/healthz |
| Source | https://github.com/Pranav-0710/reliefroute |
| Architecture details | [docs/architecture.md](docs/architecture.md) |

![Console during a drill: a truck rerouted around a confirmed flood, with the timeline of one request](docs/screenshot.png)

---

## The problem

During the Chennai floods, help requests arrive as WhatsApp voice notes, photos of handwritten lists and messages in mixed Tamil and English. Coordinators have to work out by hand:
- what each message is asking for
- which depot has the stock
- which roads are still open

Roads close while trucks are already moving, and the lessons from one flood are rarely written down before the next one.

ReliefRoute automates that chain from the moment a report arrives to a scored, completed delivery plan.

## What the agent does

Every dispatch runs the same seven stages. The web app lights them up as they complete.

```mermaid
flowchart LR
    A["Field report<br/>text, photo, voice"] --> B["1 Understand<br/>Gemini multimodal"]
    B --> C["2 Plan<br/>strategy + lessons"]
    C --> D["3 Dispatch<br/>simulator step"]
    D --> E{"4 Disruption?<br/>route blocked"}
    E -->|yes| F["5 Self-heal<br/>replan or detour"]
    F --> D
    E -->|no| G["6 Score"]
    G --> H["7 Learn<br/>lessons + policy"]
    H -.->|next episode| C
```

| Stage | What happens |
|---|---|
| 1 Understand | Gemini reads the report and any attached photo or audio. It returns structured needs (area, item, quantity, urgency 1–5) and road hazards. The agent validates the output: it clamps quantities and checks that coordinates fall inside Chennai. |
| 2 Plan | The agent picks a planning strategy: Gemini, a neural policy trained with reinforcement learning, or one of three rule-based strategies. It assigns each request to a depot, in stop order. A guardrail checks every plan Gemini produces before anything moves. |
| 3 Dispatch | The simulator loads the assignments onto trucks (2 per depot, 250 units each) and drives each truck's stops in order. It moves stock and computes leg distances, arrival times and reward. |
| 4 Disruption | On the first round, a bridge collapses on the longest leg that is not already detouring. That delivery fails. |
| 5 Self-heal | The agent sees which deliveries failed or did not fit on a truck, and replans them: a detour, a different depot or the next round. It gets up to three rounds. |
| 6 Score | The reward is converted to a percentage of the best possible outcome. |
| 7 Learn | The strategy's average score is updated, and the agent writes lessons that are fed into the next plan. |

## Try it in three minutes

The console has two tabs: **Operations** (a live relief operation) and **Simulator** (single scored episodes and training).

**Drill** (no sign-in, nothing to set up): click **Watch a drill** in the strip at the top or under **How it works**, then **Next**. The server plays the whole loop on a sandbox operation: reports, a duplicate, the agent's own proposal, a flooded road confirmed by a second source, a truck rerouted on real roads, a failed delivery, and a second wave the agent plans by itself. The real operation is neither read nor changed.

**Operations** (a laptop for the console, a phone for the field)
1. **Report.** Open https://reliefroute.vercel.app/report on a phone, type a request (any language), share your location and send. It appears in the console's **Incident queue** within 5 seconds, tagged `PHONE`. The phone shows a **Track this request** link.
2. **Report the same need again.** Send a second report for the same item in the same area. It is merged (`MERGED`, "2 reports"), not queued twice.
3. **Dispatch.** Add one or two sample reports from the console, then click **Dispatch wave**. Each truck with stops gets a route on real roads (green line on the map, `WAVE` in the log). The stock leaves the depot, and the truck shows **on route** in the **Fleet** tab.
4. **Drive.** In **Fleet**, open two trucks' driver links (or copy them to phones). Each driver sees the road route and the stops in order.
   - On one truck, tap **Problem at this stop… → Road blocked** near the other truck's route. Every action waits 6 seconds with an **Undo** button before it is sent. The console logs `BLOCKED`, then `REROUTE`: the other truck, still on the road, gets a new road route around the blockage from where it is, and its driver's page shows **Route changed** with the extra distance.
   - Tap **Delivered** on the others. The console logs `DRIVER`, then `LEARN` when the route closes.
5. **Let the agent dispatch.** Under **Autopilot**, choose **Propose**. When an urgent request is waiting (or a truck comes back, or a stop fails), the agent plans a wave by itself within 15 seconds: the plan appears as orange dashed lines on the map and as a card that says why now and why this strategy. **Approve and dispatch** sends it; **Reject…** asks for a reason, which the agent keeps as a lesson. After one approval, **Auto** lets it dispatch on its own.
6. **Follow up.** Open the reporter's tracking link to see "Truck on the way" with an ETA. Click **Situation report** for a Gemini briefing from the live data. The **Learning** tab shows which strategy the next wave will use and why.

In the **Depots** tab you can log incoming supplies or open a new depot by clicking the map. **Fleet** adds trucks, takes them out of service and recalls routes.

Without a coordinator sign-in the console is view only: it says so at the top, every coordinator control explains itself when clicked, and **Try the simulator** opens the tab where anyone can watch the agent plan, recover and learn. **How it works** (top right) explains the loop in four steps.

**Simulator**
1. Under **Training**, click **Run 5 episodes**. Click it a second time.
   - The agent plays ten random flood scenarios.
   - Watch the **Performance** panel: score per episode, the change against the first five runs, and which strategy the bandit now prefers (`rl_policy` is the trained neural policy).
2. Pick the **Tanglish** sample (or attach a photo, or record a voice note), then click **Run full episode**.
3. Read the result:
   - **Map:** orange dots are your report and blue dots are other open requests. Green lines are truck legs (depot to first stop, then stop to stop; hover for truck, stop number and arrival time). A red cross is the leg that broke; a dashed green line is the detour that replaced it.
   - **Event log:** each line is tagged with the stage that produced it.

| Log tag | Meaning |
|---|---|
| `INTAKE` | What Gemini extracted from the report |
| `STEP n` | The plan for that round, its reasoning, and each delivery |
| `ALERT` | A disruption happened (the bridge collapse) |
| `REROUTE` | A blocked delivery is being replanned |
| `GUARDRAIL` | The plan was corrected before dispatch (unknown depot, missing request, unsafe route) |
| `FAILOVER` | A Gemini model ran out of quota, so the agent switched model |
| `FALLBACK` | An external service failed, so the agent used a local method (rules, distance estimate) |
| `SCORE` | Outcome as a percentage of the best possible |
| `LESSON` | A lesson written to memory for the next run |
| `QUEUED`, `PHONE` | Incidents added to the operation from the console or from a phone |
| `MERGED`, `TRACKING` | A report matched an open request and was merged; the reporter's status link |
| `WAVE n`, `STATUS` | A dispatch wave: each truck's road route, and what is still waiting |
| `DRIVER`, `BLOCKED` | A driver recorded a stop as delivered, failed, or blocked by a road hazard |
| `HAZARD`, `CONFIRMED` | A blocked road became a hazard; a reported hazard was confirmed by a second source or a coordinator |
| `LATE` | A driver's update arrived after the server gave up on that stop: check before sending another truck |
| `REROUTE`, `CUT OFF`, `WARNING` | A truck on the road got a new route around a new hazard; a stop no road reaches went back to the queue; a driver was warned because no new route could be computed |
| `PROPOSAL Pn`, `AUTOPILOT` | The agent planned a wave by itself, and what the coordinator decided; autopilot mode changes and waves it sent |
| `LEARN` | A route closed and its real outcome was recorded |

## Live operations

```mermaid
flowchart LR
    P["Phone /report<br/>text, photo, voice, GPS"] --> I["Intake<br/>Gemini multimodal"]
    C["Console"] --> I
    I --> D{"Same need<br/>already open?"}
    D -->|yes| M["Merge<br/>one request"]
    D -->|no| Q[("Incident queue")]
    M --> Q
    Q --> AP{"Autopilot<br/>urgent? waited long?<br/>truck back?"}
    AP -->|propose| PR["Proposal<br/>coordinator approves"]
    AP -->|auto| W
    PR --> W
    Q -->|coordinator| W["Dispatch wave<br/>strategy chosen by<br/>field results,<br/>OSM road distances"]
    W --> R["Route per truck<br/>stock loaded,<br/>truck busy"]
    R --> DR["Driver phone<br/>/driver/link"]
    DR -->|delivered| L["Learn<br/>field score picks<br/>next strategy,<br/>ETA correction"]
    DR -->|"failed / not reached"| Q
    DR -->|road blocked| H["Hazard<br/>every route avoids it"]
    H --> RR["Reroute trucks<br/>already heading into it"]
    RR --> DR
    H --> Q
    L --> W
    Q --> T["Reporter<br/>/track/link"]
```

<img src="docs/driver.png" width="280" align="right" alt="Driver page after a reroute: the new road route goes around a blocked bridge on the way to Velachery">

- **Reports** from the phone page and the console go through the same multimodal intake.
  - A phone's GPS position, when inside Chennai, replaces the coordinates guessed from the text, unless it is more than 4 km from the place the report names: then the report is about somewhere else, and the named place counts. A hazard with no named place ("the road here is flooded") is put at the phone's position.
  - A need is merged into an open request when the item is the same, the place is the same and it was reported in the last 12 hours. "Same place" means within 0.5 km when both positions are GPS. When a position was guessed from a place name, which is only precise to the locality, the same locality (or within 1.5 km) is enough. The larger quantity and the higher urgency win, so two people describing one camp never send two trucks.
  - Every report gets a tracking link that shows the reporter only their own requests.
  - The report page opens without signal once a phone has visited it. A report is kept on the phone first, with its photo, voice note and position, and is sent when there is signal. On Android (Chrome, Edge, Samsung Internet) the phone sends it by itself even after the page is closed, using Background Sync, and the page shows the result and its tracking link when it is opened again; elsewhere the page has to be open. Each report has its own id, so one sent twice because the answer got lost still counts once, and the waiting time counts from when it was written.
  - The report text reaches Gemini as data, separate from the instructions, so a report cannot rewrite them. One report adds at most 6 needs and 3 hazards. A request that names no known place is listed as "location unknown": it is not drawn on the map, not merged, and no wave includes it until a coordinator uses **Set place on map**.
  - A hazard from a single report starts **unconfirmed**: it is shown, but routes do not avoid it until a second source confirms it: a report from a different client address (within 1 km; addresses are kept only as salted hashes), a driver or a coordinator. One false report, or one phone repeating it, cannot wall off part of the city.
- **A wave** plans over every waiting incident, using only the trucks that are free, their own capacities and the depots' current stock.
  - **The strategy is chosen by field results.** Each strategy's expected score is its field mean (what drivers delivered on its routes) shrunk towards its score in coordinator-run training: `(n_field × field + 3 × sim) / (n_field + 3)`, counting field data once a strategy has two closed routes. Training decides until real routes exist, and real outcomes take over as they come in. Anonymous Simulator runs have their own scores and lessons and cannot change live dispatch. The wave records the scores and a one-line reason, shown in the log and in the **Learning** tab.
  - Distances come from a road distance table computed on OpenStreetMap, with every confirmed hazard sent as an area to avoid.
  - Each truck with stops then gets a real road route with geometry and ETAs. ETAs include 10 minutes of unloading per earlier stop, multiplied by the learned ETA correction.
  - Stock leaves the depot when the truck is loaded, and the truck stays busy until its route closes.
- **Drivers** open their truck's link and mark each stop:
  - **delivered** (in full or a smaller amount)
  - **could not deliver** (with a reason)
  - **road blocked** (with their GPS position)

  When the last stop is recorded, the route closes. Undelivered relief goes back into the queue and unused cargo back into stock. Every update carries the phone's GPS position, so the server knows where the truck is.

  The driver page also reopens without signal, with the last known route. Updates are saved on the phone first and stay saved through no signal, rate limits and server errors, with retries. Each one names the route it belongs to, so an update that arrives late can never land on the truck's next route. If the server already gave up on that stop (route recalled, stop cut off), the update becomes a **late report**, and the coordinator is told. A reported delivery puts the request **on hold**, so no truck goes to people who may already be served. The coordinator then chooses **It was delivered** (the units count as delivered and leave stock) or **Send a truck** (the request is ready to dispatch again).
- **Live rerouting.** When a road is cut (a driver reports it blocked, or a reported hazard is confirmed), every truck on the road whose remaining route passes through it gets a new road route around it, starting from its last known position. A stop no road reaches any more is marked cut off: its request goes back to the queue and its cargo stays on the truck until the route closes. If the router cannot answer, the route is kept and the driver is warned instead. Rerouting that could not be finished (router down, more than 5 trucks, a timeout) is remembered and tried again about a minute later, up to 5 times, by the next driver's page or agent tick. The driver's page vibrates and shows **Route changed** with the extra distance; ETAs move with the new route, on the tracking page too.
- **Autopilot.** Off by default. In **Propose** mode the agent decides when a wave is worth sending: an urgent request (urgency 4 or more) it has not planned for yet, a request that has waited 30 minutes, or a change in the field (a truck came back, a stop failed, a road was cut). It plans the wave, shows it as a proposal (routes on the map, why now, why this strategy) and waits; a coordinator approves or rejects it, and a rejection's reason becomes a lesson. A proposal expires after 10 minutes, because trucks and requests move on. **Auto** mode sends waves itself and is only available after a coordinator has approved one proposal. The agent never plans twice within 2 minutes or while a proposal is waiting. It runs on a tick: the coordinator console sends one every 15 seconds while it is open, the report, driver and tracking pages wake it when the server's answer says a plan is due (`wake`), and any scheduler can call `POST /api/agent/tick` with the `X-Agent-Secret` header set to `AGENT_TICK_SECRET`. So reports and trucks in the field keep the agent working with no console open. A lease in the operation document stops two server instances from planning at once.
- **The feedback loop** turns every closed route into learning:
  - **Score:** an urgency-weighted share of the loaded relief that reached people, recorded per strategy. It chooses the strategy of later waves. Stops lost to a road cut after dispatch are not counted against the strategy, which routed around every hazard it knew of.
  - **ETA correction:** arrival times nudge a learned factor (actual time divided by the router's estimate) that every future ETA uses. Taps made seconds after dispatch are ignored, because they are not arrivals.
  - **Lessons:** failed and blocked stops, and the reasons coordinators give for rejecting a plan, become lessons for the planner.
  - **Hazards:** a blocked road becomes a hazard immediately, so every route avoids it. The coordinator clears it when the road reopens.
- **Resources** are managed at runtime: open depots, add trucks of any size, take trucks out of service, recall a route, log incoming supplies, close requests that need no delivery. Every change is written to the activity log with who made it.
- **Waiting requests age.** For planning, a request counts one urgency level higher for every hour it waits (never above 5), so a low-urgency need is not passed over forever. The reported urgency itself is not changed.
- **Stock forecast.** From the units requested over the last 6 hours, the console data and the situation report say how many hours each item's total stock will last, soonest first. This is in addition to the fixed "under 100 units" alert.
- **After-action export.** Coordinators can download every stop as CSV, or the whole operation as JSON, without tokens or links. `/api/metrics` shows counts only, for anyone.
- **The tracking page speaks English, Tamil and Hindi.** It picks the phone's language and has a switch; the wording is a first draft that a native speaker should check.
- **The timeline** under each request in the console tells its whole story: reports, the agent's proposals and what people decided, trucks, reroutes, deliveries and problems, and how long it took.

  <img src="docs/timeline.png" width="307" alt="Timeline of a request: reported, proposed, approved, rerouted, failed once, planned again by the agent, delivered after 119 minutes">
- **The situation report** summarises the operation: priorities, trucks out, blocked roads, stock alerts and recommended actions.
  - Gemini writes it from the live data only.
  - Stock alerts are always computed exactly (items under 100 units) rather than left to Gemini.
  - If Gemini is unavailable, a rule-based report with the same sections is produced.
- **Coordinator sign-in** is optional. With it on, only listed Google accounts can dispatch, approve proposals, change the autopilot, manage resources or reset. Everyone else sees a read-only console without driver links, without reporters' or drivers' words, with positions rounded to about 100 m and with coordinators' email addresses hidden; a reporter whose need is merged into an open request learns only its place, item and report count. Reporters and drivers never sign in; their links are the credential.
- **Uploads** are checked before they are read: a photo must be an image and a voice note audio, each at most 4 MB. Phones and the console shrink photos to 1600 px before sending.
- **State** is one JSON document in Cloud Firestore when `FIREBASE_SERVICE_ACCOUNT` is set, shared by every server instance. Every change is a conditional write that retries if another instance changed the document first, so simultaneous reports, waves and driver updates never overwrite each other. The console polls every 5 seconds. Polling pages share what a server instance read in the last 4 seconds (15 for memory), which limits one busy instance to about 27,400 Firestore reads a day for polling (the free tier allows 50,000), however many people watch; everything that decides or writes reads fresh.
<br clear="right">

## Architecture

```mermaid
flowchart LR
    subgraph Clients["Browsers and agents"]
        UI["Console<br/>static/index.html"]
        PH["Reporter phone<br/>report.html, track.html"]
        DRV["Driver phone<br/>driver.html"]
        EXT["Other agents<br/>Gemini CLI, Google ADK"]
    end
    subgraph Server["FastAPI app on Vercel"]
        API["main.py<br/>REST API, sign-in check"]
        MCP["mcp_server.py<br/>MCP endpoint"]
        OPS["ops.py<br/>queue, waves, routes,<br/>rerouting, drivers, resources"]
        AUTO["autopilot.py<br/>when to dispatch,<br/>proposals"]
        AG["agent.py<br/>intake, planning, guardrails,<br/>failover, learning"]
        SIM["env.py<br/>simulator and planner sandbox"]
        RD["roads.py<br/>road routing"]
    end
    subgraph Google["Google"]
        GEM["Gemini API"]
        FS[("Cloud Firestore<br/>operation, memory")]
        FA["Firebase Auth<br/>coordinator sign-in"]
    end
    OSM["OpenStreetMap routing<br/>Valhalla, no key"]
    UI --> API
    PH --> API
    DRV --> API
    EXT -->|JSON-RPC| MCP
    UI -.->|Google sign-in| FA
    API --> OPS
    API --> AUTO
    AUTO --> OPS
    MCP --> OPS
    MCP --> AG
    OPS --> AG
    OPS --> RD
    AG <--> SIM
    AG --> GEM
    OPS <--> FS
    AG <--> FS
    RD --> OSM
```

- **Agent (`agent.py`)** holds the decision logic: multimodal intake, planning strategies, the guardrail, Gemini failover, reflection, the bandit and learning from field outcomes.
- **Live operations (`ops.py`)** run the dispatch loop: queue, duplicate merging, waves (planned, then committed), routes, rerouting of trucks on the road, driver updates, resources and situation reports. The web API and the MCP server call the same functions.
- **Autopilot (`autopilot.py`)** decides when a wave is worth sending, turns it into a proposal or sends it, and handles approval, rejection and expiry.
- **Simulator (`env.py`)** follows the OpenEnv contract (`reset`, `step`, `state`). Training plays thousands of episodes in it. A live wave uses it as a sandbox for planning, with the real depots, free trucks and road distances. `relief_openenv/` packages the same simulator as an OpenEnv environment server.
- **Learned policy (`policy.py`)** runs the network trained by `rl/train_policy.py` in plain Python from `policy_weights.json`, so the deployed app needs no PyTorch.
- **Road routing (`roads.py`)** asks a Valhalla server on OpenStreetMap data for distance tables and truck routes, with active hazards as areas to avoid. If it fails, it falls back to straight-line estimates and the log says so.
- **State (`store.py`)** is two JSON documents, the operation and the agent's memory, in Cloud Firestore with conditional writes, or local files for development.
- **Coordinator sign-in (`auth.py`)** verifies Firebase ID tokens (Google accounts) against a list of coordinator emails.
- **Every keyed API is Google's:** Gemini, Firestore and Firebase Authentication. Road routing uses the public OpenStreetMap Valhalla server, which needs no key. The Google Maps Routes API is still wired into the simulator for travel times when a key with that API is available.

The request lifecycle, simulator rules, scoring formula, learning loop and every failure path are documented with diagrams in [docs/architecture.md](docs/architecture.md).

## How it meets the brief

| Requirement | How ReliefRoute does it | Where |
|---|---|---|
| End to end | A phone report becomes an incident, a planned road route, a driver's stop, a delivery and a lesson. The steps in between need no human. With the autopilot on, the agent also decides when to dispatch; a coordinator approves its proposals (or lets it dispatch alone), and people do the driving. | `ops.py`, `autopilot.py`, `agent.run_episode` |
| Multimodal | Text, images and audio go to Gemini in a single call. The browser converts microphone recordings to WAV. | `agent.intake`, `static/report.html` |
| Feedback loop | In the simulator, every episode's score updates the policy and lesson memory. In live operations, drivers' outcomes update the field score per strategy, which chooses the next wave's strategy, the ETA correction and the lessons; a blocked road reroutes the trucks already on the road; a rejected proposal becomes a lesson. | `agent.record_field_route`, `agent.choose_live_strategy`, `ops.reroute_affected`, `autopilot.reject` |
| Self-learning | 1. A neural dispatch policy trained with REINFORCE (PyTorch) in the simulator. 2. An epsilon-greedy bandit learns online which strategy scores best in simulation. 3. Field results from real routes take over the strategy choice from the simulator as they come in. 4. Gemini writes lessons that are injected into later planning prompts. 5. A travel-time correction learned from drivers' real arrival times. | `rl/train_policy.py`, `agent.select_strategy`, `agent.choose_live_strategy`, `agent.record_field_route` |
| Self-healing | Rerouting trucks on the road around a newly cut road, from where they are, and returning cut-off stops to the queue; guardrail repair of bad plans; retries and a per-call timeout; a quota circuit breaker with model failover; a rule-based fallback for every Gemini step; straight-line estimates when the road router fails, and a driver warning when it cannot reroute; conditional writes that retry on conflicts; a lease so two servers never plan at once; duplicate reports merged instead of double-dispatched | `ops.reroute_affected`, `agent.repair`, `agent.gemini_json`, `ops.plan_wave`, `autopilot.tick`, `store.update` |
| Google APIs | Gemini, Cloud Firestore and Firebase Authentication, all with Google keys. Road routing uses OpenStreetMap, which needs no key. | `agent.py`, `store.py`, `auth.py`, `roads.py` |
| Deployable | Live on Vercel. A Dockerfile is included for Cloud Run. | `Dockerfile` |
| MCP | The agent's tools are exposed over MCP (Streamable HTTP) | `mcp_server.py` |

## Reinforcement learning

`rl/train_policy.py` trains a dispatch policy with REINFORCE (PyTorch) by playing simulated floods. In every round it makes two decisions with two small networks (one hidden layer of 24 units each):
- **which request to load next**, which also sets each truck's stop order
- **which depot serves it**, which also picks the truck

While deciding, the policy simulates the trucks exactly as the simulator loads them. Its features therefore see:
- the real arrival time at each stop
- the leg each truck would actually drive (previous stop to next stop) and whether that leg crosses a flood
- the space left on the truck, stock coverage, and how scarce the item is

Training uses a **group-relative baseline**, as in GRPO: each scenario is played 8 times, and every attempt is judged against the other attempts on the same scenario, so easy and hard scenarios no longer blur the signal. The run used 32,000 episodes on a laptop CPU.

The simulator has two modes. The **normal** mode has one bridge collapse after the first plan. The **hard** mode (`reset(hard=True)`) is closer to a real flood:
- about half of the flooded roads are unknown at planning time, and a truck that meets one stops short and reveals it
- a second bridge collapses in round 2
- 1 to 3 new urgent requests arrive after round 1
- depots hold about 60% of the usual stock
- every leg runs at 60 to 120% of the planned speed

The policy in the repository was trained on the hard mode (32,000 episodes, about 14 minutes on a laptop CPU). Evaluation uses 500 scenarios it never saw during training, with the mid-delivery bridge collapse switched on:

| Strategy | Normal mode | Hard mode |
|---|---|---|
| Trained policy (`rl_policy`) | **80.5%** | **54.6%** |
| Same networks before training | not measured | 48.8% |
| `urgency_first` (best hand-written rule) | 80.0% | 52.6% |
| `nearest_first` | 79.2% | 48.6% |
| `fifo` (naive baseline) | 32.9% | 15.6% |

Paired on the same 500 scenarios (`python rl/paired.py`), the trained policy beats `urgency_first` by **+1.94 points on the hard mode (95% CI +1.20 to +2.68; it wins 281, ties 26, loses 193)** and by **+0.54 points on the normal mode (95% CI +0.28 to +0.79)**. Every strategy loses about 27 points on the hard mode, so there is far more room to improve there than in the normal mode, where the best rule is already close to the ceiling.

Training on the normal mode first and then on the hard mode (a curriculum, `--init`) was tried and was worse on the hard mode (53.7%), so the repository keeps the policy trained on the hard mode directly.

The exported weights reproduce the PyTorch result exactly (54.6% on the hard mode) in pure Python, and that is what the live app runs as the `rl_policy` strategy. Reproduce the table without PyTorch with `python rl/evaluate_hard.py`.

![Training curve](docs/rl_training.png)

To retrain:

```bash
pip install -r requirements-train.txt
python rl/train_policy.py --hard --episodes 32000 --batch 64 --group 8 --hidden 24 --lr 0.005
```

Leave out `--hard` to train on the normal mode. This writes `policy_weights.json`, `rl/results.json` and `docs/rl_training.png`.

## OpenEnv environment

`relief_openenv/` packages the simulator as a standard [OpenEnv](https://github.com/huggingface/OpenEnv) environment:
- typed `ReliefAction`, `ReliefObservation` and `ReliefState` models
- a server built with OpenEnv's `create_app`
- a typed `ReliefEnvClient`
- an `openenv.yaml` manifest that passes `openenv validate --level static`

Any OpenEnv-compatible trainer can therefore use it, for example TRL's GRPO.

```bash
pip install "openenv>=0.9"
uvicorn relief_openenv.server.app:app --port 8001
```

```python
from relief_openenv import Assignment, ReliefAction, ReliefEnvClient

with ReliefEnvClient(base_url="http://localhost:8001").sync() as env:
    result = env.reset(seed=7)
    while not result.done:
        plan = [Assignment(need_id=n["id"], depot_id="D1") for n in result.observation.pending_needs]
        result = env.step(ReliefAction(assignments=plan))
    print(result.observation.score)
```

Episodes run over OpenEnv's WebSocket session, one simulator per session. To build a container (from the repository root): `docker build -f relief_openenv/server/Dockerfile -t reliefroute-openenv .`

## Run it locally

Requirements: Python 3.10 or newer. A Gemini API key from https://aistudio.google.com/apikey is optional; without one, the agent runs entirely on its rule-based fallbacks.

```bash
git clone https://github.com/Pranav-0710/reliefroute.git
cd reliefroute
python -m venv .venv
```

Activate the environment. On Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
$env:GEMINI_API_KEY = "your-key"
```

On macOS or Linux:

```bash
source .venv/bin/activate
export GEMINI_API_KEY="your-key"
```

Install the dependencies and start the server:

```bash
pip install -r requirements.txt
uvicorn main:app --port 8080
```

Open http://localhost:8080.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | no | – | Enables Gemini. `GOOGLE_API_KEY` also works. |
| `MAPS_API_KEY` | no | the Gemini key | Key for the Maps Routes API |
| `GEMINI_MODELS` | no | `gemini-flash-latest,gemini-3.8-flash,gemini-3.5-flash-lite` | Order in which models are tried |
| `MEMORY_PATH` | no | `memory.json` (`/tmp/memory.json` on Vercel) | Where memory is stored |
| `OFFLINE` | no | – | Set to `1` to force rule-based mode, even when a key is present |
| `FIREBASE_SERVICE_ACCOUNT` | for a deployment | – | Service-account key JSON (raw or base64). When set, memory and the live operation are stored in Cloud Firestore and shared by every server instance; otherwise local JSON files are used. |
| `GEMINI_DAILY_BUDGET` | no | `300` | Gemini calls one server instance may make per UTC day. Past it, the agent uses its rule-based fallbacks. |
| `ROUTER_URL` | no | `https://valhalla1.openstreetmap.de` | Valhalla road router. `off` disables road routing (straight-line estimates). |
| `COORDINATOR_EMAILS` | no | – | Comma-separated Google accounts allowed to coordinate. Together with `FIREBASE_WEB_API_KEY` it turns coordinator sign-in on. |
| `FIREBASE_WEB_API_KEY` | no | – | The Firebase web app's `apiKey` (public by design) |
| `FIREBASE_PROJECT_ID` | no | the service account's project | Firebase project for sign-in |
| `OPS_PATH` | no | `ops.json` (`/tmp/ops.json` on Vercel) | Where the live operation is stored without Firestore |
| `AGENT_TICK_SECRET` | no | – | Lets a scheduler (for example a cron job) run the autopilot while no console is open, by calling `POST /api/agent/tick` with this value in the `X-Agent-Secret` header |

### Tests

```bash
pytest -q
```

The 91 tests run without network access or an API key. Gemini, the road router and Firebase sign-in are replaced by fakes. The OpenEnv test is skipped if the `openenv` package isn't installed. They cover:
- the simulator contract and truck rules: capacity, stop order, arrival times, a full fleet
- recovery after a blocked route
- guardrail repair
- the trained policy running without PyTorch
- the bandit learning to avoid the weakest strategy
- scores staying within 0–100% across 120 episodes
- the quota circuit breaker and the daily Gemini budget
- per-client rate limits
- keyword intake
- the MCP handshake and tool calls
- the OpenEnv environment and server
- Firestore conditional writes under a concurrent update
- live operations:
  - phone reports placed by GPS, with a working tracking link
  - duplicate reports merged
  - waves loading stock and sending trucks out
  - drivers delivering in full or in part, failing, or reporting a blocked road, and what each one does to the queue, stock, hazards and memory
  - the learned ETA correction
  - recalls, depots, trucks, restocks and closing requests, with their guards
  - hazards sent to the router as areas to avoid only once confirmed, and the fallback when the router is down
  - coordinator sign-in protecting every change, and driver links, reporters' words, exact positions and coordinators' emails hidden from the public view
  - the situation report and its fallback
  - the strategy choice moving from simulator results to field results, and blocked roads not counted against a strategy
  - report text kept apart from Gemini's instructions, the per-report caps, requests with no known place, and upload type and size checks
  - a blocked stop after a gap in the stop numbers (a crash before)
  - rerouting: only trucks whose remaining route crosses a confirmed hazard; a driver's blocked road rerouting another truck over the API; a cut-off stop returning its request to the queue and every unit to stock; a warning instead of a new route when the router is down
  - the autopilot: proposals and approval, double approval, rejection becoming a lesson, the cool-down, expiry, auto mode only after an approval, the lease, requests with no known place skipped, batching of non-urgent requests, switching it off while a plan is running, and its endpoints needing a coordinator or the scheduler secret
  - late driver updates staying off the truck's next route and reaching the coordinator as late reports
  - a merged report returning nothing someone else wrote, and the public view and MCP tools hiding drivers' words
  - a hazard needing a second source (not the same report, not the same phone)
  - planners only choosing depots with a free truck
  - anonymous Simulator runs leaving the live strategy and lessons unchanged, and a coordinator's training counting
  - approving a proposal rerouting around a hazard confirmed since it was planned
  - no truck sent to a stop the router says no road reaches
  - a late delivery holding its request, settling it either way, and every unit still accounted for, on a closed route and on one still out
  - no wave including a request with no known place until a coordinator sets it
  - the autopilot waking up after an expired proposal, for news that arrives while it plans, after its server dies, and when a request gets worse or supplies or trucks arrive
  - proposals withdrawn when a manual wave overtakes them, and an approval that can send nothing refused
  - rerouting computed again when the route changes meanwhile, and finished later when the router was down or too many trucks were affected
  - a phone far from the place it names, hazards without a place, polls sharing Firestore reads, and mangled links
  - the drill running the real loop without touching the operation
  - field pages waking the agent only when a plan is due, through a public nudge that says nothing else
  - a report sent again by a phone that heard no answer counting once, and one that waited for signal being as old as the need
  - the service worker keeping page shells only
- the full web flow

## Use it from another agent (MCP)

The MCP endpoint is stateless Streamable HTTP with JSON responses.

| Tool | Input | Returns |
|---|---|---|
| `parse_field_report` | `text` | Structured needs and hazards |
| `dispatch_relief` | `text`, optional `chaos` | Deliveries, self-heal events, score and new lessons |
| `train_agent` | optional `episodes` (1–5) | Strategy and score for each episode |
| `get_operation` | – | Live figures, waiting incidents, trucks on routes with their stops, active hazards |
| `get_memory` | – | Lessons, policy statistics and recent scores |

List the tools:

```bash
curl -s https://reliefroute.vercel.app/mcp -H "Content-Type: application/json" -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

Call a tool:

```bash
curl -s https://reliefroute.vercel.app/mcp -H "Content-Type: application/json" -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"dispatch_relief","arguments":{"text":"Adyar: 200 people need drinking water, urgent"}}}'
```

Gemini CLI (`~/.gemini/settings.json`):

```json
{ "mcpServers": { "reliefroute": { "httpUrl": "https://reliefroute.vercel.app/mcp" } } }
```

Google ADK:

```python
from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams

reliefroute = McpToolset(connection_params=StreamableHTTPConnectionParams(url="https://reliefroute.vercel.app/mcp"))
```

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Web app |
| `GET` | `/healthz` | Status, whether Gemini and the trained policy are available, model order, today's Gemini budget use |
| `POST` | `/api/dispatch` | Multipart form: `text`, `chaos`, optional `image`, `audio`, `memory`. Runs one full episode for the report. |
| `POST` | `/api/train` | JSON `{"episodes": 1-20, "chaos": true}`. Runs simulated episodes. Open to anyone; only a coordinator's run informs the live strategy choice. |
| `GET` | `/api/scenario` | A sample scenario for the initial map |
| `POST` | `/api/drill` | Plays the whole loop on a sandbox and returns its frames, for anyone. Uses no Gemini quota. |
| `GET` | `/api/memory` | Current memory, plus `live_choice`: the strategy the next live wave would use, each strategy's simulator, field and expected scores, and why |
| `POST` | `/api/memory/reset` | Clear memory (coordinator) |
| `POST` | `/mcp` | MCP JSON-RPC endpoint |
| `GET` | `/api/config`, `/api/me` | Sign-in configuration for the browser; whether the caller is a coordinator |
| `GET` | `/report` | Field reporter phone page |
| `GET` | `/sw.js` | Service worker: opens the report and driver pages without signal |
| `POST` | `/api/reports` | Multipart form: `text`, optional `image`, `audio`, `lat`, `lng`, `source`, `rid` (the phone's id of this report, 32 hex digits: a repeat returns the first result) and `age_min` (how long it waited for signal). Adds or merges incidents and returns a `track_url`. |
| `GET` | `/api/ops` | Operation state and summary figures. Driver links only for coordinators. |
| `POST` | `/api/ops/wave` | Plans and sends out one wave over all waiting incidents (coordinator). 409 if nothing is waiting or no truck is free. |
| `POST` | `/api/ops/sitrep` | Situation report as text plus structured sections (coordinator) |
| `GET` | `/api/metrics` | Counts only (waiting, trucks out, delivered, archive), the stock run-out forecast and the Gemini budget. No places, people or links. |
| `GET` | `/api/ops/export?format=csv\|json` | After-action export (coordinator): one CSV row per stop, or the whole operation as JSON. No tokens or links; CSV cells cannot run as spreadsheet formulas. |
| `POST` | `/api/ops/reset` | Starts a new operation (coordinator) |
| `POST` | `/api/ops/depots` | JSON `{"name", "lat", "lng"}`: opens a depot (coordinator) |
| `POST`, `PATCH` | `/api/ops/trucks`, `/api/ops/trucks/{id}` | Adds a truck `{"depot_id", "capacity"}`; changes `capacity` or `in_service` (coordinator) |
| `POST` | `/api/ops/restock` | JSON `{"depot_id", "item", "qty", "note"}`: logs incoming supplies (coordinator) |
| `POST` | `/api/ops/routes/{id}/recall` | Ends a route early; unvisited stops return to the queue (coordinator) |
| `POST` | `/api/ops/hazards/{id}/clear` | Marks a road reopened, or dismisses an unconfirmed report (coordinator) |
| `POST` | `/api/ops/hazards/{id}/confirm` | Confirms a reported hazard: routes avoid it, and trucks heading into it are rerouted (coordinator) |
| `PUT` | `/api/agent/autopilot` | JSON `{"mode": "off" \| "propose" \| "auto", "min_urgency", "max_wait_min"}` (coordinator). `auto` needs one approved proposal first. |
| `POST` | `/api/agent/nudge` | One autopilot step for anyone, sent by the field pages when an answer had `wake: true`. Plans only when the autopilot's own rules say a plan is due; answers only `{"acted": true/false}` |
| `POST` | `/api/agent/tick` | One autopilot step: plans a proposal or a wave if one is due, otherwise says why not (coordinator, or `X-Agent-Secret`) |
| `POST` | `/api/proposals/{id}/approve` | Sends out a proposal's trucks, re-checked against the current state (coordinator). 409 once expired or already decided. |
| `POST` | `/api/proposals/{id}/reject` | JSON `{"reason"}`: turns a proposal down; the reason becomes a lesson (coordinator) |
| `POST` | `/api/ops/incidents/{id}/close` | JSON `{"reason"}`: closes a request that needs no delivery (coordinator) |
| `POST` | `/api/ops/incidents/{id}/place` | JSON `{"lat", "lng", "zone"}`: gives a request with no known place its location; an empty `zone` uses the nearest known area (coordinator) |
| `POST` | `/api/ops/incidents/{id}/late-report` | JSON `{"delivered": true \| false}`: settles a request on hold (coordinator) |
| `GET` | `/driver/{token}`, `/api/driver/{token}` | Driver page and the truck's current route |
| `POST` | `/api/driver/{token}/stops/{n}` | JSON `{"outcome": "delivered" \| "failed" \| "blocked", "qty", "note", "lat", "lng", "route_id"}`. A blocked road reroutes other trucks; the response lists them. `late` is set when the server had already given up on that stop. |
| `GET` | `/track/{token}`, `/api/track/{token}` | Reporter's status page and data |

"(coordinator)" means a signed-in coordinator when sign-in is on; with it off, the console is open to anyone with the link.

Each client address is limited, per 10 minutes, to:

| Action | Limit |
|---|---|
| Single-episode dispatches | 8 |
| Field reports | 12 |
| Waves | 30 |
| Situation reports | 6 |
| Training requests | 60 |
| Resource changes | 60 |
| Driver stop updates | 120 |
| Autopilot ticks | 240 |
| Driver, tracking and metrics lookups | 900 |
| Drills | 6 |
| Costly MCP tool calls | 10 |
| Resets | 5 |

Over a limit, the server returns HTTP 429 with a `Retry-After` header.

## Repository layout

| Path | Contents |
|---|---|
| `env.py` | Flood simulator: depots, trucks, requests, floods, the bridge collapse, reward |
| `agent.py` | Intake, planning strategies, guardrail, Gemini failover and budget, Maps ETAs, reflection, bandit, memory |
| `policy.py` | Learned policy: features, decision procedure, pure-Python inference |
| `policy_weights.json` | Trained policy weights |
| `rl/train_policy.py`, `rl/results.json` | PyTorch REINFORCE training and its evaluation results |
| `relief_openenv/` | The simulator as an OpenEnv environment: models, server, client, manifest, Dockerfile |
| `main.py` | FastAPI server: web app, REST API, MCP route, sign-in checks, rate limits |
| `mcp_server.py` | MCP protocol handling and tool definitions |
| `ops.py` | Live operations: queue and merging, waves, routes, rerouting, drivers, resources, tracking, situation reports |
| `autopilot.py` | When the agent dispatches by itself: triggers, proposals, approval, rejection, the lease |
| `drill.py` | The drill: the operation loop played on a sandbox |
| `roads.py` | Road distance tables and truck routes on OpenStreetMap (Valhalla), hazards avoided |
| `auth.py` | Coordinator sign-in: Firebase ID token verification |
| `store.py` | Storage: Cloud Firestore over REST with conditional writes, or local JSON files |
| `static/index.html` | The coordinator console with Operations and Simulator tabs (single file, no build step) |
| `static/report.html`, `static/track.html` | The field reporter phone page and the reporter's status page |
| `static/driver.html` | The driver's route page |
| `static/sw.js` | Service worker for opening the report and driver pages without signal |
| `.github/workflows/tick.yml` | Calls the agent tick on GitHub's schedule once it is configured (in practice every few hours) |
| `test_app.py` | Automated tests |
| `Dockerfile` | Container image for Cloud Run or any container host |
| `docs/architecture.md` | Diagrams and technical reference |

## Deployment

The live app runs on Vercel, which detects the FastAPI app in `main.py` automatically:

```bash
npx vercel deploy --prod
```

Set these under the project's Environment Variables first:
- `GEMINI_API_KEY`
- `FIREBASE_SERVICE_ACCOUNT`: a service-account key from a Firebase project with a Firestore database (the free Spark plan is enough)

The live deployment also sets `GEMINI_MODELS=gemini-3.5-flash-lite,gemini-flash-latest,gemini-3.8-flash`, which starts with the model that has the most free-tier quota.

To turn on coordinator sign-in:
1. In the same Firebase project, open **Authentication → Sign-in method** and enable **Google**.
2. Under **Authentication → Settings → Authorized domains**, add your deployment's domain.
3. Under **Project settings → General → Your apps**, register a web app and copy its `apiKey`.
4. Set `FIREBASE_WEB_API_KEY` to that key and `COORDINATOR_EMAILS` to the coordinators' Google accounts.

Field pages already wake the agent whenever a report arrives or a driver or reporter page is open. For the clock-based triggers (a request that has waited too long, a proposal that expired) to fire while nothing at all is happening, something has to call the tick on a clock. GitHub's scheduler is free but runs late: asked for every 5 minutes, it ran 8 times in 3 days here. A real scheduler such as Google Cloud Scheduler or cron-job.org can call every minute: `POST https://<your site>/api/agent/tick` with the header `X-Agent-Secret`. To use the included GitHub workflow, `.github/workflows/tick.yml`, instead:
1. Make up a long random value, for example with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
2. On the server, set it as the environment variable `AGENT_TICK_SECRET` and redeploy.
3. On GitHub, under **Settings → Secrets and variables → Actions**, add it as the secret `AGENT_TICK_SECRET`, and add the variable `AUTOPILOT_URL` with the site's address.
4. Under **Actions → Autopilot tick**, choose **Run workflow** to test it. Deleting the variable turns it off again.

To run on Google Cloud Run instead, use the included Dockerfile. This needs a project with billing enabled:

```bash
gcloud run deploy reliefroute --source . --region asia-south1 --allow-unauthenticated --set-env-vars GEMINI_API_KEY=your-key
```

## Known limitations

- **Road routing uses a public server.** Live routes come from the public FOSSGIS Valhalla instance on OpenStreetMap data. It is free, has no service guarantee, and asks for fair use; a real deployment should run its own Valhalla (`ROUTER_URL`). Drive times assume normal roads, so the learned ETA correction is what adapts them to flood conditions. When the router is unreachable, the agent plans on straight-line estimates and says so. The Google Maps Routes API is not used for live routes: it needs a Google Cloud project with billing, and ours is closed.
- **Hazards are circles.** A reported flood or a driver's blocked road is an area of fixed radius (0.8 km for reports, 0.5 km from drivers), not the exact flooded segment. A hazard that covers a stop itself cannot be avoided and is not sent to the router; the driver is warned instead.
- **A "second source" is a different address.** Two people on the same network (a camp's Wi-Fi, a carrier's shared address) count as one, so a coordinator has to confirm; someone switching networks counts as two. The address is read from the right of `X-Forwarded-For`, counting `TRUST_PROXY_HOPS` proxies (default 1); set it to the number of proxies in front of the app.
- **Saved reports are sent in the background only on Android.** Chrome, Edge and Samsung Internet send a saved report with the page closed; Safari and Firefox have no Background Sync, so there it is sent when the report page is open again. Private browsing windows may refuse to store it; the page then says it was not sent. An offline page needs one earlier visit with signal.
- **A late report needs a person.** A request on hold waits for a coordinator, however urgent it is. If a second truck was already out when the report arrived, that truck keeps going until a coordinator recalls it. Requests with no known place also wait for a coordinator: the reporter is not asked for the place.
- **The autopilot needs a tick.** Serverless functions do not run in the background, so the autopilot plans only when something calls it: the coordinator console every 15 seconds while it is open, a field page whose answer said a plan is due, or a scheduler with `AGENT_TICK_SECRET` (the included GitHub workflow asks for every 5 minutes but in practice runs every few hours, and GitHub pauses it after 60 days without a commit). With no console, no field activity and no scheduler, nothing is planned by itself. Rerouting does not depend on it: it runs as part of the driver's or reporter's request.
- **The drill's reports are prepared.** They are written as Gemini would return them, so a drill costs no AI quota. Everything after that is the real code; drivers are played 4 minutes behind their ETA.
- **Truck positions come from drivers' taps.** There is no live GPS tracking: rerouting starts from the position sent with the driver's last update, or the last stop, or the depot. At most 5 trucks are rerouted at once; the rest are warned and rerouted about a minute later.
- **Gemini quota is limited.** The deployment uses the Gemini free tier, which allows few requests per day. When a model is exhausted, the circuit breaker moves to the next one. If every model is exhausted, the agent continues on rule-based intake and planning, which only understands English keywords and known area names.
- **Duplicate detection is a rule.** Same item, same place (0.5 km between GPS positions; the same locality when a position is guessed from the text), within 12 hours. Two genuinely different groups in one locality reported without GPS are merged; the coordinator sees the report count on the request and can still dispatch more.
- **Links are the credentials for drivers and reporters.** Anyone holding a truck's driver link can record its stops, and a new operation issues new links. Coordinator sign-in is off until it is configured (see Deployment); while it is off, anyone with the console link can dispatch and reset. Rate limits and the daily Gemini budget are kept per server instance.
- **The simulator data is simulated.** In the Simulator tab, depot stock, the other requests, flood zones and the bridge collapse are generated, and distances are straight lines times 1.3. Live operations use real roads but start from three example depots with 400 units of each item.
- **The RL policy is trained offline and is small.** Its weights are updated in training, not while the app runs; online learning is the bandit, the lessons and the field feedback. It beats the best hand-written rule by about 2 points on the hard simulator and half a point on the normal one. Gemini itself is not fine-tuned.
- **Field results compare unlike scores.** The field score (share of loaded relief delivered) and the simulator score (share of the best possible outcome) are both percentages but not the same measure; blending them is a deliberate approximation until enough real routes exist. Live waves never explore: a strategy that is never chosen gets no field data.
- **One document per operation.** The live operation is a single Firestore document (limit 1 MiB). Old routes drop their road geometry, and finished requests, closed routes, waves, restocks and cleared hazards beyond fixed limits are trimmed (totals are kept in an archive), so the document stays small for a long operation. It is still one document, so heavy simultaneous writes retry on conflict.

## Next steps

- Train a small open language model as the planner with GRPO (Hugging Face TRL) against the `relief_openenv` server.
- Retrain the RL policy on real road distances and on the field outcomes collected by live operations.
- Use the Google Route Optimization API (or a self-hosted solver) for the truck routes once a billed project is available.
- Split the operation into per-incident documents for very large operations, and add per-organisation workspaces.
- Connect real depot inventory and an SMS or WhatsApp intake line.

## Author

Built by jey pranav ([@Pranav-0710](https://github.com/Pranav-0710)).

## License

MIT. See [LICENSE](LICENSE).

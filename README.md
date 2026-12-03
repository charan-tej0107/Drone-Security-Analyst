# Drone Security Analyst Agent

An AI security analyst for a docked drone that patrols a property. It reads telemetry and video frames
(images or text descriptions) and describes what each frame shows. It recognises the same people and
vehicles across patrol passes, so it can say things like "the blue Ford F150 entered twice today". It
indexes every frame in a searchable database and raises graded security alerts with recommended
actions. It answers follow-up questions about the recorded history and summarises the session in one
sentence or a full report.

![Security overview dashboard](docs/img/overview.png)

**Report:** [docs/Report.pdf](docs/Report.pdf) · **Demo videos:** _[add links]_ · **Demo script:** [docs/demo_script.md](docs/demo_script.md)

| Brief asks for | Here |
|---|---|
| Simulated telemetry and video frames | Drone simulator, scripted patrol, **text frames in the brief's format**, real video via OpenCV |
| Identify objects and events, log them with context | VLM (Claude or local **BLIP + YOLOS**) plus a signature tracker: *"Blue Ford F150 spotted at Garage, 12:00"* |
| Real-time alerts from predefined rules | 9 rules, e.g. *"Person in black hoodie loitering at Main Gate, 00:01 at night"* |
| Frame-by-frame indexing, query by time or object | SQLite + FTS5. *"show all truck events"* |
| Feature spec, architecture, tests | [feature_spec](docs/feature_spec.md) · [architecture](docs/architecture.md) · [diagrams](docs/diagrams.md) (+ PNGs in `docs/img/`) · [testing](docs/testing.md) · [scalability](docs/scalability.md) |
| Report (PDF) | [docs/Report.pdf](docs/Report.pdf) |
| VLM scripts, LangChain agent, context management | [`vision/`](vision) · [`agent/`](agent) · [`agent/context.py`](agent/context.py) |
| **Bonus:** video summary, follow-up questions | One-sentence summary plus report. *"What objects were in the video?"*, *"When was **it** last seen?"* |

---

## Contents

[Setup](#setup) · [Running](#running) · [How it works](#how-it-works) · [Security rules](#security-rules) ·
[Analyst agent](#analyst-agent) · [Configuration](#configuration) · [CLI reference](#cli-reference) ·
[Data storage](#data-storage) · [Performance](#performance) · [Architecture](#architecture) ·
[Design decisions](#design-decisions) · [Limitations](#limitations-and-next-steps) ·
[Troubleshooting](#troubleshooting) · [Deploying](#deploying-to-streamlit-community-cloud) ·
[Screenshots](#screenshots)

## Setup

Requires Python 3.10 or newer. Tested on Windows 11 with Python 3.11, CPU only.

```powershell
git clone https://github.com/charan-tej0107/Drone-Security-Analyst.git; cd Drone-Security-Analyst
python -m venv .venv; .venv\Scripts\activate         # optional
pip install -r requirements-local.txt   # full install: app + local vision models + tests
```

`requirements.txt` is the core app only (what Streamlit Cloud installs). `requirements-local.txt` adds
torch, transformers, the Ollama client and pytest.

**Vision models.** Everything runs without them, but real video gets much better with a model.
Pick one:

* **Local, no API key:** Hugging Face BLIP + YOLOS-tiny, about 1 GB, downloaded once and run on CPU
  (the packages come with `requirements-local.txt`):
  ```powershell
  python -c "from huggingface_hub import snapshot_download as d; [d(r) for r in ('Salesforce/blip-image-captioning-base','hustvl/yolos-tiny')]"
  ```
* **Claude (best quality):** copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY=...`. This
  enables Claude for frame analysis, the analyst agent and the AI briefing.
* **Local LLM agent (optional):** set `DSA_OLLAMA_MODEL=llama3.1` with Ollama running.

## Running

```powershell
streamlit run app.py                 # dashboard at http://localhost:8501 (first launch seeds a demo patrol)
python -m pytest -q                  # 25 tests + 1 opt-in VLM test ($env:DSA_TEST_HF=1)
python run_cli.py --text sample_data/text_frames.txt --summary --ask "show all truck events" --ask "Did the blue Ford F150 enter twice today?"
python run_cli.py --video sample_videos/night_patrol_sample.mp4 --backend hf --start 23:58 --zone "Main Gate"
python scripts/benchmark.py          # scalability test → docs/scalability.md
python scripts/make_sample_video.py  # regenerate the sample video
```

### Dashboard pages
| Page | What it shows |
|---|---|
| **Overview** | KPIs, latest camera view per zone, alert feed, activity timeline, severity donut, site map with patrol path and alert hotspots |
| **Live Monitoring** | Run a **simulated patrol**, **text frames** (editable, in the brief's format) or **video** (upload). Video settings: start time, zone, sampling, loitering threshold. Missions run in the background, so you can switch pages while they process (progress and a Stop button in the sidebar). Shows the annotated live feed, telemetry, detections, live map, event log and replay slider |
| **Detection Logs** | Tracked objects (sightings, visits, zones, alerts), events and raw detections, with filters and CSV export |
| **Security Alerts** | Severity cards, evidence frames, recommended responses, acknowledge/reopen |
| **Frame Search** | Full-text and filtered search over indexed frames |
| **AI Analyst** | Chat with suggested questions, evidence thumbnails, and a reasoning trace (tool calls and resolved follow-ups) |
| **Video Summary** | One-sentence summary, key moments, objects of interest, actions, timeline, markdown report and optional Claude briefing |

### Text-frame input (the brief's format)
```text
Frame 1 | Time: 11:58 | Location: Gate | No activity, gate closed
Frame 2 | Time: 12:00 | Location: Garage | Blue Ford F150 parked outside garage
Frame 9 | Time: 00:01 | Location: Gate | Person in black hoodie loitering at gate
```
`Frame 1: Blue truck at gate`, `Time: 00:01, Location: Gate, Frame: …`, `00:05 Back Fence - …` and JSON
lists are accepted too. Output from `run_cli.py --text sample_data/text_frames.txt`:
```text
  Log:   Blue Ford F150 spotted at Garage, 12:00 – parked outside garage (first sighting).
  Alert: [HIGH] Person in black hoodie loitering at Main Gate, 00:01 at night – 3 sightings over 4 min (since 23:57:00).
  Alert: [CRIT] Possible intrusion: Person in black hoodie climbing fence at Back Fence.
Q: Did the blue Ford F150 enter twice today?
A: **Yes** – the **Blue Ford F150** entered the property **twice** (18:40 at Main Gate; 00:15 at Main Gate)…
```

---

## How it works

Every frame, from any source, goes through the same five steps:

1. **Ingest.** A frame arrives with drone telemetry (time, position, altitude, heading, battery, zone).
   It comes from the scripted simulator, a line of text in the brief's format, or a frame sampled from a
   video (at most one every `DSA_FRAME_SAMPLE_SECONDS`, at least 15 frames for short clips).
2. **Describe.** The vision backend returns a one-line description plus a list of objects, each with a
   category (person, vehicle, animal…), colour, make/type, activity and a bounding box.
3. **Track.** Each object gets an attribute signature such as `vehicle:blue:ford f150`. The tracker
   matches it against earlier passes and logs an **event** only when something changes: first sighting,
   reappearance (a new visit), zone change or entry through the gate.
4. **Check rules.** The [rules engine](#security-rules) turns tracks and telemetry into graded alerts.
   Identical alerts are suppressed for 10 minutes, so one loiterer doesn't flood the feed.
5. **Index.** The frame, objects, events and alerts are written to SQLite, and the description goes into
   an FTS5 full-text index, ready for search and for the analyst agent.

### The demo site

The simulator and the site map model a fictional gated warehouse, **Northgate Logistics Yard**
(about 200 m × 140 m), with the drone dock in the middle:

| Zone | Type |
|---|---|
| Main Gate | perimeter |
| Parking Lot, Office, Garage, Loading Dock | normal |
| Warehouse | restricted |
| Back Fence | restricted, perimeter |

Zones and their sizes live in [`config.py`](config.py). Change them there to model a different property.

## Security rules

Nine rules run on every frame ([`detection/security_rules.py`](detection/security_rules.py)). "Night"
means 22:00–05:00. Registered staff and vehicles (security guard, hi-vis worker, white delivery van,
silver Toyota Corolla) never trigger the person or vehicle rules.

| Rule | Fires when | Severity |
|---|---|---|
| `perimeter_breach` | A person is climbing, cutting, jumping or forcing their way in | critical |
| `restricted_zone` | A person is inside the Warehouse or at the Back Fence | critical at night, else high |
| `loitering` | The same person is seen 3+ times in one zone over 3+ minutes | high |
| `after_hours_activity` | A person is seen at night | high at a perimeter zone, else medium |
| `repeated_vehicle` | The same vehicle makes 3+ separate visits within 24 h | medium (high at night after 4+ visits) |
| `vlm_flag` | The vision model itself notes something suspicious | medium |
| `low_battery` | Drone battery is below 25 % | medium |
| `vehicle_after_hours` | An unregistered vehicle is at the Main Gate at night | low |
| `animal_activity` | An animal is near a perimeter zone | low |

Each alert carries a recommended response, the evidence frame and the object's signature. Thresholds
(night hours, loitering time, visit counts, cooldown, registered signatures) are fields of `RuleConfig`
in [`config.py`](config.py).

## Analyst agent

The agent answers questions about the recorded session through six LangChain tools
([`agent/tools.py`](agent/tools.py)). The tools are its only access to the data, so every answer is
grounded in the database and cites frames.

| Tool | Returns |
|---|---|
| `get_session_overview` | Time span, frame/detection/object counts, alerts by severity, activity per zone |
| `search_frames` | Full-text search over frame descriptions, filterable by category, colour, zone and time |
| `list_events` | First sightings, reappearances, zone changes and entries in time order |
| `list_alerts` | Alerts, newest first, filterable by severity, rule, zone and time |
| `object_history` | How many times, when and where an object was seen, with visit and entry counts |
| `zone_activity` | Per-zone frames, detections by category and alerts |

It runs on Claude when `ANTHROPIC_API_KEY` is set, on Ollama when `DSA_OLLAMA_MODEL` is set, and on a
built-in offline planner otherwise, so it works with no LLM at all. Follow-ups such as *"when was **it**
last seen?"* are resolved against the previous answer ([`agent/context.py`](agent/context.py)).

Questions to try:

* *What happened tonight?* · *Show all truck events* · *List critical alerts*
* *Did the blue Ford F150 enter twice today?* · *When was it last seen?*
* *Who was at the Back Fence after midnight?* · *Zone activity at Main Gate*

## Configuration

All settings are optional. Put them in `.env` (copy [`.env.example`](.env.example)) or set them as
environment variables.

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | _(unset)_ | Enables Claude for frame analysis, the analyst agent and the AI briefing |
| `DSA_CLAUDE_MODEL` | `claude-opus-5-5` | Claude model for the agent and briefing |
| `DSA_CLAUDE_VISION_MODEL` | same as above | Claude model for frame analysis |
| `DSA_OLLAMA_MODEL` | _(unset)_ | Local Ollama model for the agent, e.g. `llama3.1` |
| `DSA_VISION_BACKEND` | `auto` | `auto` · `claude` · `hf` · `opencv` · `simulated` |
| `DSA_AGENT_BACKEND` | `auto` | `auto` · `claude` · `ollama` · `offline` |
| `DSA_FRAME_SAMPLE_SECONDS` | `2.0` | Maximum gap between sampled video frames |
| `DSA_MAX_VIDEO_FRAMES` | `60` | Cap on frames taken from one video |
| `DSA_DB_PATH` | `data/drone_security.db` | SQLite database location |
| `DSA_DEBUG` | `false` | Extra logging |

With `auto`, video uses Claude if a key is set, else the local BLIP + YOLOS models if they are
downloaded, else OpenCV. The simulated patrol uses the scenario's ground truth, and text frames use the
text parser. If a model call fails on a frame, that frame falls back to the offline analyzer.

## CLI reference

`run_cli.py` prints logs, alerts and answers in the brief's format.

| Option | Meaning |
|---|---|
| `--text FILE` | Process a text-frame script (`-` for the built-in sample) |
| `--simulate` | Run the scripted night patrol |
| `--video FILE` | Process a video file |
| `--backend NAME` | Vision backend: `auto` · `hf` · `claude` · `opencv` · `simulated` · `text` |
| `--start HH:MM` | Video only: timestamp of the first frame (default `23:58`) |
| `--zone NAME` | Video only: zone the drone is over, or `patrol` to move between zones (default `Main Gate`) |
| `--ask "QUESTION"` | Ask the analyst agent; repeat for several questions |
| `--summary` | Print the session summary |
| `-q`, `--quiet` | Only logs and alerts, no per-frame lines |

Choose one of `--text`, `--simulate` or `--video`.

## Data storage

Everything is stored locally under `data/` (git-ignored):

* `data/drone_security.db`: SQLite with tables `sessions`, `frames`, `objects`, `events`, `alerts` and
  the FTS5 index `frames_fts`. Each mission is a separate session; pick one in the dashboard sidebar.
* `data/frames/`: the annotated frame images shown in the dashboard and used as alert evidence.

To start fresh, use **Data management** in the dashboard sidebar or delete the `data/` folder. The
ER diagram is in [docs/diagrams.md](docs/diagrams.md).

## Performance

From [docs/scalability.md](docs/scalability.md) (16-thread CPU, no GPU):

* **Pipeline:** 435–856 frames/s for text frames, with every frame tracked, rule-checked and indexed;
  50,000 frames fit in a 51 MB database.
* **Queries:** full-text and alert lookups take tens of milliseconds at 50,000 frames.
* **Agent context:** the session digest stays at about 600 tokens whether the session has 1,000 or
  50,000 frames.
* **Vision model:** BLIP + YOLOS on CPU takes about 6 s per frame, so the model, not the pipeline, sets
  real-time throughput. A GPU or 2–3 worker processes keep up with one drone at one frame every 2 s.

---

## Architecture

```
Telemetry + frames ─▶ Vision (Claude │ HF BLIP+YOLOS │ OpenCV │ text parser) ─▶ Tracker ─▶ events ─┐
 (sim │ text │ video)                                                             └▶ Rules ─▶ alerts ─┤
                                                                                                      ▼
          Dashboard / CLI ◀── Analyst agent (LangChain tools · Claude │ Ollama │ offline) ◀── SQLite + FTS5
                         ◀── Summariser (1 sentence · report · Claude briefing)          (frames, objects, events, alerts)
```
Full description: [docs/architecture.md](docs/architecture.md). Mermaid flowcharts, sequence and ER
diagrams: [docs/diagrams.md](docs/diagrams.md).

```
app.py              Streamlit dashboard        run_cli.py        CLI (logs/alerts/Q&A in the brief's format)
pipeline.py         orchestration (generators) config.py         zones, rules, backends
drone/              telemetry simulator · scripted scenario · text-frame parser
vision/             frame renderer · video sampling · Claude / HF (BLIP+YOLOS) / OpenCV / text analyzers
detection/          signature tracker + events · security rules engine
database/           SQLite schema + queries · frame indexer & search (FTS5)
agent/              LangChain tools · analyst agent (Claude / Ollama / offline) · context management
utils/summarizer.py one-sentence summary · digest · Claude briefing
ui/components.py    theme, camera tiles, alert cards, SVG site map, Altair charts
scripts/            benchmark.py (scalability) · make_sample_video.py
tests/              26 unit + end-to-end tests (1 opt-in)
docs/               feature spec · architecture · diagrams (+ img/) · testing · scalability · Report.pdf · demo_script
```

## Design decisions

1. **Pluggable perception, deterministic decisions.** Vision is probabilistic and swappable: Claude, a
   local Hugging Face model, OpenCV, or text. Alerting is rule-based, explainable and unit-tested. The
   VLM's own judgement only adds a `vlm_flag`.
2. **BLIP + YOLOS for the local VLM, not CLIP.** CLIP only scores an image against labels you already
   have. BLIP writes a free-text caption, which is what a security log needs, and YOLOS adds boxes and
   counts. Both run on CPU with no key. Claude is preferred when a key is available because it returns
   structured attributes (make, clothing, activity) in one call.
3. **Attribute-signature tracking.** A patrolling drone sees a place again minutes later, so pixel
   trackers don't apply. Matching category, colour and make across passes gives visits and entries
   ("entered twice today").
4. **Log changes, not frames.** Events fire on first sighting, return, zone change or entry. This keeps
   the log readable and makes counting questions answerable.
5. **The agent works through tools.** Six LangChain tools are its only access to data, so answers are
   grounded and cite frames. The same tools serve Claude, Ollama and an offline planner, so the agent
   works with no LLM at all.
6. **Bounded context.** A fixed-size session digest plus compressed conversation memory means prompt
   size doesn't grow with video length or chat length. Details are fetched on demand.
7. **Offline first.** Graders can run everything without keys or a GPU. Better models are drop-in
   upgrades.

## Limitations and next steps

* **Generic local captions.** BLIP-base can't name vehicle makes. Next: run the Claude VLM path end to end,
  or a stronger open model such as Qwen2-VL or Florence-2 on a GPU.
* **Weak offline fallback.** OpenCV reaches precision about 0.75 and recall about 0.35 on synthetic frames.
  Use the Hugging Face models or Claude for real footage.
* **Speed.** The local VLM takes about 6 s per frame on CPU. Real time needs a GPU or a small worker pool
  (see [scalability](docs/scalability.md)).
* **Simulated telemetry.** Video files have no flight log, so telemetry for uploaded video is simulated. A
  real deployment would read live FlytBase drone telemetry and RTSP video.
* **Lookalike objects merge.** Two identical blue F150s share one signature. Next: licence-plate OCR and
  appearance embeddings (CLIP / re-ID).
* **Search and scale.** Next: a vector index for semantic frame search, pre-aggregated track tables
  (object history is 2.6 s at 50,000 frames) and Postgres for multi-site use.
* **Fixed rules.** Next: per-site anomaly baselines (what is normal at the gate on a Tuesday) alongside the
  rules.

## Troubleshooting

| Problem | Fix |
|---|---|
| Video shows few or no detections | Install the local models (see [Setup](#setup)) or set `ANTHROPIC_API_KEY`. The OpenCV fallback only finds large moving shapes |
| A real video raises no alerts | Most rules depend on time and place. Set the start time to night (e.g. 23:58) and the zone to Main Gate or Back Fence, and sample enough frames (lower "Max seconds between frames") |
| First video mission is slow to start | The first Hugging Face load reads about 1 GB from disk; later missions reuse the loaded models |
| About 6 s per frame | Expected for BLIP + YOLOS on CPU; use Claude or a GPU for faster analysis |
| Agent gives short, templated answers | No LLM is configured, so the offline planner is answering. Set `ANTHROPIC_API_KEY` or `DSA_OLLAMA_MODEL` |
| Dashboard shows old sessions | Pick the session in the sidebar, or clear data under **Data management** |

## Deploying to Streamlit Community Cloud

1. Push the repo to GitHub and sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
   Allow access to private repositories if the repo is private.
2. **Create app** from your GitHub repo: repository `charan-tej0107/Drone-Security-Analyst`,
   branch `main`, main file `app.py`.
3. **Advanced settings**: Python **3.11**. Optionally add secrets (they become environment variables):
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
4. Click **Deploy**. The first build takes a few minutes; the first launch seeds a demo patrol.

Notes for the hosted app:

* Cloud installs only `requirements.txt`, so there is **no local BLIP + YOLOS** (too large for the free
  tier's memory). Simulated patrol, text frames and the agent work fully; uploaded video uses OpenCV, or
  Claude if `ANTHROPIC_API_KEY` is set.
* Storage is temporary: the database and uploads reset whenever the app restarts or sleeps.

## Screenshots

| | |
|---|---|
| ![Live monitoring](docs/img/live_monitoring.png) **Live Monitoring** | ![Security alerts](docs/img/security_alerts.png) **Security Alerts** |
| ![Detection logs](docs/img/detection_logs.png) **Detection Logs** | ![Frame search](docs/img/frame_search.png) **Frame Search** |
| ![AI analyst](docs/img/ai_analyst.png) **AI Analyst** | ![Video summary](docs/img/video_summary.png) **Video Summary** |



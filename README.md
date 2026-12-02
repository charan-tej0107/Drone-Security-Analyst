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
| Report (PDF) | [docs/Report.pdf](docs/Report.pdf) (source: [docs/report.html](docs/report.html)) |
| VLM scripts, LangChain agent, context management | [`vision/`](vision) · [`agent/`](agent) · [`agent/context.py`](agent/context.py) |
| **Bonus:** video summary, follow-up questions | One-sentence summary plus report. *"What objects were in the video?"*, *"When was **it** last seen?"* |

---

## Setup

Requires Python 3.10 or newer. Tested on Windows 11 with Python 3.11, CPU only.

```powershell
git clone https://github.com/<your-username>/Drone-Security-Analyst.git; cd Drone-Security-Analyst
python -m venv .venv; .venv\Scripts\activate         # optional
pip install -r requirements.txt
```

**Vision models.** Everything runs without them, but real video gets much better with a model.
Pick one:

* **Local, no API key:** Hugging Face BLIP + YOLOS-tiny, about 1 GB, downloaded once and run on CPU:
  ```powershell
  pip install torch transformers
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
| **Live Monitoring** | Run a **simulated patrol**, **text frames** (editable, in the brief's format) or **video** (upload or sample). Video settings: start time, zone, sampling, loitering threshold. Missions run in the background, so you can switch pages while they process (progress and a Stop button in the sidebar). Shows the annotated live feed, telemetry, detections, live map, event log and replay slider |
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

## AI tools used in development

| Tool | Used for | Impact |
|---|---|---|
| **Claude Code** (Opus 5.5, desktop app) | Turned my 7-module plan and reference dashboard screenshots into the modular codebase. Generated the rules engine, signature tracker, SQLite/FTS5 schema, LangChain tools and agent loop, BLIP + YOLOS fusion, text parser, Streamlit UI, tests, benchmark and docs. Drove the running dashboard in its browser pane to find UI bugs. Reproduced and fixed the Detection Logs crash I reported, diagnosed why my phone video raised no alerts (3 frames, a daytime timestamp, zone hopping), fixed the Ruff warnings VS Code showed me, and audited the project against the brief twice, closing 7 gaps | I set the plan and priorities, tested with my own video, reported bugs, and decided which gaps to close. _[Add your own estimate of time saved and what you changed yourself]_ |
| **Claude (VLM / agent backend)** | Optional runtime backend for frame analysis (structured outputs) and the analyst agent (tool use) | Best-quality descriptions and reasoning when a key is available |
| **Hugging Face** BLIP + YOLOS | Local VLM backend | Meaningful captions and detections offline |

> **Before submitting:** add your own reflection here and in the report (section 10). Say what you
> customised yourself, where the AI was wrong and you corrected it, and what was new to you. The brief
> asks for specifics, e.g. "Claude Code generated the LangChain agent; I customised the prompt and rules".

## Limitations and next steps

* **OpenCV fallback is weak:** precision about 0.75, recall about 0.35 on synthetic frames. Use HF or
  Claude for real footage.
* **HF on CPU takes 2–6 s per frame.** Real-time needs a GPU or a small worker pool (see
  [scalability](docs/scalability.md)).
* **Video files have no flight log**, so telemetry for uploaded video is simulated. A real deployment
  would read FlytBase drone telemetry.
* **Lookalike objects merge:** two identical blue F150s share one signature. Next steps: licence-plate
  OCR, appearance embeddings (CLIP / re-ID) for identity, a vector index for semantic frame search, and
  live RTSP ingest.

Testing details: [docs/testing.md](docs/testing.md).

## Submission checklist

- [x] Code: VLM scripts (`vision/`), LangChain agent (`agent/`), context management (`agent/context.py`), tests (`tests/`)
- [x] README with setup, run instructions, design decisions and AI tools
- [x] Design artifacts: `docs/diagrams.md` + `docs/img/diagram_*.png`, feature spec, architecture
- [x] Testing documentation: `docs/testing.md` (26 tests, scenarios, emergency responses)
- [x] Scalability test: `scripts/benchmark.py` → `docs/scalability.md`
- [x] Report: `docs/Report.pdf`. Fill in the yellow placeholders (name, links, your reflection) and re-export
- [ ] Demo videos with voiceover. Follow `docs/demo_script.md` and add the links above and in the report
- [ ] Private GitHub repo with **assignments@flytbase.com** added as a collaborator
- [ ] Email: report PDF + video links (view access for anyone with the link)

Re-export the report after editing `docs/report.html`:
```powershell
& "C:\Program Files\Google\Chrome\Application\chrome.exe" --headless=new --no-pdf-header-footer --print-to-pdf="$PWD\docs\Report.pdf" "file:///$($PWD -replace '\\','/')/docs/report.html"
```

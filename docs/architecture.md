# Architecture

Diagrams (Mermaid): [diagrams.md](diagrams.md). Requirements: [feature_spec.md](feature_spec.md).

```
 Inputs                         Vision (pluggable)                  Core                     Storage
 ──────                         ──────────────────                  ────                     ───────
 Drone simulator ──┐            Claude VLM (structured JSON) ─┐
 Text frames ──────┼─ frame ──▶ HF BLIP caption + YOLOS boxes ┼─▶ Signature tracker ──▶ events ─┐
 Video (OpenCV) ───┘  +telem    OpenCV fallback / text parser ┘    │                             ├─▶ SQLite + FTS5
                                                                   └─▶ Rules engine ──▶ alerts ─┘    + frame JPEGs
                                                                                                        │
                                  Streamlit dashboard · run_cli.py ◀── Analyst agent / Summariser ◀────┘
```

`pipeline.py` wires the stages. `run_simulation()`, `run_text()` and `run_video()` are generators that
yield one `FrameResult` per frame. The dashboard renders each result live, the CLI prints it, and tests
consume it synchronously.

## Inputs

| Source | Module | Telemetry | Notes |
|---|---|---|---|
| Scripted patrol | `drone/scenario.py` + `vision/frame_renderer.py` | simulator | 30 synthetic low-light aerial frames with an on-screen display; ground truth for testing |
| Text frames | `drone/text_frames.py` | from the text (time, location) + simulator | The brief's format: `Frame 1 \| Time: 00:01 \| Location: Gate \| Blue truck at gate`. Four line formats plus JSON; rolls past midnight |
| Video | `vision/video_processor.py` | simulator, pinned to a zone or patrolling | User sets the start time; short clips are sampled more densely (≥ 15 frames) |

`DroneSimulator` produces position (local m → lat/lon), altitude, heading, speed, status
(PATROL / INVESTIGATE / RETURN) and battery. Battery drains in flight and recharges on the dock when
there is a long gap between frames.

## Vision backends (`vision/image_analyzer.get_analyzer`)

| Backend | When used | What it gives |
|---|---|---|
| **Claude VLM** (`claude-opus-5-5`) | video, when `ANTHROPIC_API_KEY` is set | Pydantic-validated JSON: description, objects (label, category, colour, make, activity, bbox), threat hint |
| **Hugging Face** (`hf_analyzer.py`) | video, when no key is set and the models are cached | BLIP caption ("a woman driving a car…") plus YOLOS-tiny COCO boxes. Pixel colour per box; make/activity borrowed from the caption |
| **OpenCV** | video fallback | Lab-colour saliency, MOG2 motion and HOG people → generic labels |
| **Text parser** (`text_parser.py`) | text frames | Every person, vehicle and animal mention with colour, make, clothing and activity |
| **Simulated** | scripted patrol | Scenario ground truth |

`FallbackAnalyzer` wraps model backends. If a call fails (network, quota, parsing), the frame is
analysed offline instead and the patrol continues.

**Why BLIP and not CLIP:** CLIP scores an image against labels you already have; it can't describe a
scene. BLIP generates a caption, which is what a security log needs. YOLOS adds what BLIP lacks: boxes
and counts. **Why Claude as the primary VLM:** one call returns structured attributes (make, clothing,
activity) and a risk note, which BLIP and YOLOS can't do.

## Tracking and events (`detection/object_detection.py`)

* **Identity:** each object gets a signature `category:colour:make` (e.g. `vehicle:blue:ford f150`). A
  drone sees a zone again minutes later, so pixel trackers such as IoU or optical flow don't apply.
  Attributes do. For colour estimates that flicker between frames (OpenCV/YOLOS people), colour stays
  in the label but is left out of the signature.
* **Visits:** a new visit starts after an 8-minute gap. **Entries:** counted once per visit when the
  activity says entering or arriving.
* **Events** are logged only on change, in the brief's format: *"Blue Ford F150 spotted at Garage,
  12:00 – parked outside garage (first sighting)."* The types are `object_detected`,
  `object_reappeared`, `zone_change` and `object_entered`.

## Rules engine (`detection/security_rules.py`)

| Rule | Trigger | Severity |
|---|---|---|
| `after_hours_activity` | unauthorised person 22:00–05:00 | MEDIUM, or HIGH at a perimeter |
| `loitering` | same person, same zone, at least 3 sightings and at least 3 min (patrol) or N s (video) | HIGH |
| `restricted_zone` | unauthorised person in Warehouse or Back Fence | HIGH, or CRITICAL at night |
| `perimeter_breach` | climbing, forcing, "trying" a door, breaking, jumping | CRITICAL |
| `repeated_vehicle` | unregistered vehicle on 3 or more separate visits in 24 h | MEDIUM, HIGH at night after 3 visits |
| `vehicle_after_hours` | unregistered vehicle at the gate at night | LOW |
| `animal_activity` | animal at a perimeter zone (once per zone per cooldown) | LOW |
| `vlm_flag` | the VLM's threat hint (e.g. caption mentions climbing or fire) | MEDIUM |
| `low_battery` | battery below 25 % | MEDIUM |

Duplicates are suppressed by a cooldown, or once per key for count-based rules. Registered staff and
vehicles are whitelisted in `config.RuleConfig.authorized_signatures`. Every alert carries a
recommended action.

## Frame index (`database/`)

SQLite (WAL mode) with tables `sessions`, `frames` (telemetry, description, objects JSON, image paths),
`objects`, `events` and `alerts`, plus an **FTS5** table over descriptions and object text with
synonyms (F150 → "truck pickup"). Indexes on time, zone, signature and category. `FrameIndexer.search`
combines full-text search with category, colour, zone and time filters. Performance is in
[scalability.md](scalability.md).

## Agent and context management (`agent/`)

**Tools:** six LangChain `@tool`s are the agent's only access to data: `get_session_overview`,
`search_frames`, `list_events`, `list_alerts`, `object_history` (sightings, visits, entries, zones)
and `zone_activity`. Answers are always grounded in the index.

**Backends:**
* **Claude:** an Anthropic SDK tool-use loop over the LangChain tools' schemas. Effort medium,
  refusal fallback, at most 8 steps.
* **Ollama:** LangGraph `create_react_agent` with `ChatOllama`.
* **Offline planner:** deterministic intent and entity extraction over the same tools. It covers
  inventory, entries/visits, first/last seen, zone activity, alerts, time windows, recommendations and
  summaries. LLM backends fall back to it on error.

**Context management (`agent/context.py`):**

| Layer | What it holds | Why |
|---|---|---|
| `SessionContext` | A bounded digest of the **whole video**: span, counts, top tracked objects with visits and zones, top alerts. Rebuilt from the DB for every LLM question | The agent knows the whole session without the prompt growing with video length. Details come from tools |
| `ConversationMemory.turns` | Last 6 Q/A pairs verbatim | Natural follow-ups |
| `ConversationMemory.summary` | Older turns compressed to one line each (last 20 kept) | Conversation context stays bounded however long the chat runs |
| Entity focus | Last object, zone and category discussed | Resolves "it", "that vehicle", "there". Shown in the reasoning trace |

## Summarisation (`utils/summarizer.py`)

`build_summary` gives the threat level, key alerts, objects of interest, timeline and recommendations.
`one_sentence_summary` gives a single sentence (bonus). `narrative_summary` asks Claude for a
shift-handover briefing when a key is set.

## Design choices

* **Offline first:** every feature runs without network or keys. Model backends improve quality but
  aren't required to run anything.
* **Events ≠ detections:** logging only on change keeps logs readable and makes "how many times"
  questions answerable.
* **Deterministic rules on top of AI perception:** perception is probabilistic, but the decision to
  alert must be explainable and testable, and thresholds live in config. The VLM's own judgement only
  adds a `vlm_flag`.
* **Generators everywhere:** the same pipeline powers live UI streaming, the CLI, tests and the
  benchmark.

# Demo video script (screen recording + voiceover)

The brief asks for one or more recordings **for each goal**: video processing, context summaries, agent
recommendations, the scalability test and innovative features. Each needs your **voiceover**; videos
without one may be misjudged. Below are five short clips of about 2–3 minutes each, around 12 minutes in
total. Record with OBS Studio, Xbox Game Bar (`Win + Alt + R`) or Loom. Upload to Google Drive or YouTube
(unlisted) and set the link to **"Anyone with the link can view"**.

The voiceover lines are a guide. Say them in your own words.

## Before recording

```powershell
cd D:\FLYTBASE\Drone-Security-Analyst
python -m pytest -q                     # should print 25 passed, 1 skipped
streamlit run app.py
```
* Browser at 1600×900 or larger. Close unrelated tabs. Use dark mode.
* Optional: in the sidebar, open **Data management → Clear all data**, then **Run scripted patrol again**
  for a clean session list.
* Have a terminal ready in the project folder for clips 4 and 5.
* Useful deep links: `http://localhost:8501/?page=Video%20Summary`,
  `http://localhost:8501/?page=AI%20Analyst&ask=What%20objects%20were%20in%20the%20video%3F`

---

## Clip 1 – Video processing and real-time alerts (≈3 min)

| Do | Say |
|---|---|
| Open **Overview** | "This is the Drone Security Analyst Agent. A docked drone patrols a warehouse yard. Every frame plus its telemetry is analysed, indexed and checked against security rules." |
| **Live Monitoring** → *Simulated patrol* → **Start mission** (delay 0.35 s) | "Here's a night patrol from 23:30. On the left is the drone feed with detections and on-screen telemetry: altitude, heading, GPS, battery. On the right is live telemetry and a site map with the patrol path." |
| Point at the log as the F150 returns (≈23:56) | "The system recognises the *same* blue Ford F150 across passes. On its third separate visit it raises a repeat-vehicle alert." |
| At 00:01 | "At 00:01 a person in a black hoodie has been at the gate for three minutes, so it raises a loitering alert, high severity, at midnight. That's the exact example from the brief." |
| At 00:05–00:07 | "Then they climb the back fence and try the warehouse door: two critical alerts, each with a recommended response." |
| Switch source to **Upload video** and pick a short **real** clip (people or cars; the synthetic sample video is cartoon-like and gives poor captions). Set **start 23:58**, **Drone position = Warehouse**, backend **hf** → Start. The first model load takes a little while | "Real video works the same way. OpenCV samples the frames and a local Hugging Face model describes each one: BLIP for the caption, YOLOS for the boxes. I set the footage time and the zone the drone is watching." |
| Point at the captions | "These descriptions come from the vision model. Because this is the restricted warehouse at night, a person in frame is critical." |

## Clip 2 – Frame descriptions, text frames and indexing (≈2 min)

| Do | Say |
|---|---|
| **Live Monitoring** → *Text frames* → show the text area → Start | "The brief asks to simulate frames as text with telemetry, like 'Frame 1, Time 00:01, Location: Gate'. This mode parses exactly that format." |
| Terminal: `python run_cli.py --text sample_data/text_frames.txt -q` | "The same pipeline from the command line. The logs read 'Blue Ford F150 spotted at Garage, 12:00' and the alert 'Person loitering at Main Gate, 00:01', exactly like the brief's sample output." |
| **Frame Search** → type `truck`, then filter *person* + *Main Gate* | "Every frame is indexed in SQLite with full-text search, so I can query by object, colour, zone or time. 'Truck' finds the F150 because the index stores synonyms." |
| **Detection Logs** → Tracked objects | "Tracked objects show sightings, separate visits, zones and alerts. Staff and registered vehicles are whitelisted." |

## Clip 3 – Agent recommendations and follow-up questions (≈3 min)

| Do | Say |
|---|---|
| **AI Analyst** → "Show all truck events recorded today" | "The analyst agent answers from the index through LangChain tools. It never makes things up, and it cites frames." |
| "What objects were in the video?" | "That's the brief's bonus question: an inventory of everything seen." |
| "Did the blue Ford F150 enter twice today?" | "It counts *entries*, not just sightings. Yes, twice, at 23:32 and 00:11, with a recommendation to check the licence plate." |
| Type "When was it last seen?" → open **Reasoning trace** | "Context management: 'it' resolves to the F150 from the previous question. The trace shows the resolution and the tool call." |
| "What should security do next?" | "Recommendations are ranked by severity: escalate the breach, dispatch a guard, warn the loiterer." |
| Mention backends | "With an API key, Claude drives this agent with the same tools. Without one, a deterministic planner answers, so it never breaks." |

## Clip 4 – Context summaries (≈2 min)

| Do | Say |
|---|---|
| **Video Summary** | "At the top is a one-sentence summary of the whole session (bonus feature), then key moments as evidence frames, objects of interest, recommended actions and the full timeline." |
| Click **Download report** | "The shift report downloads as Markdown." |
| Terminal: `python run_cli.py --summary` | "The agent's context is bounded: a compact digest of the whole video plus compressed conversation memory, so the prompt doesn't grow with the length of the video." |

## Clip 5 – Scalability test and tests (≈2 min)

| Do | Say |
|---|---|
| Terminal: `python scripts/benchmark.py --sizes 1000,10000 --render 0` (about 20 s), then open `docs/scalability.md` | "This benchmark ingests a synthetic week of frames through the whole pipeline. It handles hundreds of frames per second, and search queries stay in tens of milliseconds at 50,000 frames. The slowest, object history, takes about 2.6 seconds, and the doc says how I'd fix it." |
| Point at the 40 s → 46 ms note | "The benchmark found a real problem: filtering by object took 40 seconds at 50,000 frames because of a missing index. After the fix it takes 46 milliseconds." |
| Point at the vision-cost section | "The real bottleneck is the vision model, about 6 seconds per frame on CPU. Real time needs about three workers or one GPU, and the pipeline is built for that." |
| Terminal: `python -m pytest -q` | "There are 26 automated tests, including one that checks the brief's three sample outputs word for word." |

## Closing line (end of the last clip)

"To recap: simulated telemetry and video in, meaningful frame descriptions, context-aware logs, real-time
graded alerts, a searchable frame index, and an agent that answers follow-up questions and summarises the
video. All of it runs offline, with Claude as a drop-in upgrade. Thanks for watching."

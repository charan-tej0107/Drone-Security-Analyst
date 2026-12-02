# Feature Spec: Drone Security Analyst Agent

## Problem

A docked drone patrols a fixed property every day and produces hours of video and telemetry. No one
watches all of it. Incidents are found the next morning, if they are found at all. Recurring patterns,
such as the same pickup coming back four times in one night, are almost never noticed. The footage
exists, but nobody can search it or act on it in time.

## Value to property owners

> **The agent turns every drone patrol into a searchable, written security log and raises an alarm
> the moment something needs a human.**

| For the owner / security team | How the agent delivers it |
|---|---|
| **Faster response to incidents** | Rules run on every frame as it is analysed. A person climbing the back fence at 00:04 produces a *critical* alert with a recommended action in the same processing step, not the next morning. |
| **Fewer missed patterns** | Objects are tracked across patrol passes. "Blue Ford F150 entered twice today, seen on 4 separate visits" is logged automatically and escalated as a repeat-vehicle alert. |
| **Minutes instead of hours of review** | Every frame is indexed with time, location, description and objects. The question "show all truck events" replaces scrubbing through footage. |
| **Lower guarding cost** | One operator supervises the drone and answers alerts instead of watching screens. Staff and registered vehicles are whitelisted, so they don't create false alarms. |
| **Evidence and handover** | Every alert links to its annotated evidence frame. A one-sentence summary and a full shift report are generated automatically. |

## Users

* **Security operator / guard:** needs live alerts with clear next steps, and quick answers to
  questions.
* **Property or facility manager:** wants daily summaries, trends and evidence for incidents.

## Key requirements

1. **R1: Real-time detection and alerting.** Each frame (image or text description) plus its telemetry
   must be analysed in a single pass. People, vehicles and animals are identified with attributes
   (colour, make, clothing, activity). Predefined rules raise graded alerts with recommended actions:
   after-hours activity, loitering, restricted zone, perimeter breach, repeated vehicle, low battery.
   Duplicate alerts are suppressed.
   *Acceptance:* "Person loitering at main gate, 00:01" is raised in the frame where the threshold is
   crossed. Staff never trigger alerts.

2. **R2: Context-aware logging across the day.** The same object must be recognised across frames and
   patrol passes, and its sightings grouped into visits and entries. Only meaningful changes are
   logged: first sighting, re-appearance, zone change and entry.
   *Acceptance:* "Blue Ford F150 spotted at Garage, 12:00" is logged once, not on every frame.
   "Did the F150 enter twice today?" is answered correctly.

3. **R3: Frame-by-frame indexing and natural-language querying.** Every frame must be stored with
   timestamp, location, telemetry, description and objects, and be queryable by time, object, colour
   and zone. An agent answers follow-up questions grounded only in the index.
   *Acceptance:* "show all truck events" returns every F150 frame with times. "When was it last seen?"
   resolves "it" from the previous question.

## Out of scope for the prototype

Real drone SDK integration (FlytBase APIs), live RTSP ingest, licence-plate OCR, face recognition,
multi-site deployments and user accounts. The architecture leaves a place for each of these. See
[architecture.md](architecture.md).

## Success metrics, in a pilot

* Time from event to alert is under the per-frame processing time: about 3–7 s with the local VLM on
  CPU, and well under 1 ms with text frames.
* At least 95 % of scripted incidents raise the correct rule. The test suite covers each rule.
* Operator review time per night drops from roughly 60 minutes of video to under 5 minutes of
  log and alerts.

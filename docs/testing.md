# Testing & validation

## How to run

```powershell
python -m pytest -q                       # 25 automated tests, about 30 s, fully offline
$env:DSA_TEST_HF=1; python -m pytest -q   # + the Hugging Face VLM test (loads BLIP/YOLOS, slow)
python scripts/benchmark.py               # scalability test → docs/scalability.md
python run_cli.py --text - --summary --ask "show all truck events"   # end-to-end smoke test
```

Each test gets its own temporary SQLite database, so the suite never touches dashboard data.

## Automated test cases (`tests/test_system.py`)

| # | Test | What it verifies | Brief requirement |
|---|---|---|---|
| 1 | `test_drone_telemetry_moves_and_drains_battery` | Simulator advances time, moves to zones, drains battery, gives valid GPS | Simulated telemetry |
| 2 | `test_zone_lookup` | Every zone centre maps back to its zone | Telemetry → location |
| 3 | `test_tracker_counts_visits_and_zone_changes` | Same truck: one event per visit / zone move, not per frame; visits counted | Logging with context |
| 4 | `test_midnight_loitering_alert` | Person at gate 23:58–00:02 → after-hours + **one** loitering alert (HIGH, "night") | "alert triggered at midnight" |
| 5 | `test_no_night_alert_during_day_or_for_staff` | Daytime person and night-time guard raise nothing | False-positive control |
| 6 | `test_restricted_zone_and_breach_are_critical_at_night` | Climbing at Back Fence 00:05 → CRITICAL restricted_zone + perimeter_breach | Emergency response |
| 7 | `test_repeated_vehicle_alert_once_per_visit_count` | 3rd separate visit → exactly one repeated-vehicle alert | "entered twice today" |
| 8 | `test_vehicle_type_synonyms` | F150 → truck, delivery van → van | "show all truck events" |
| 9 | `test_simulation_pipeline_indexes_everything` | 30-frame patrol: frames, events, alerts, images and object JSON all stored | Frame indexing |
| 10 | `test_frame_search` | FTS "truck", person@Main Gate, "hoodie" after midnight | Query by time or object |
| 11 | `test_agent_tools_and_offline_answers` | Tools return correct rows; agent answers truck, loitering, after-midnight and zone questions | Agent Q&A |
| 12 | `test_time_parsing_resolves_across_midnight` | "00:05", "11:50 pm", "midnight" resolve to the right date | Time queries |
| 13 | `test_summary` | Threat level, objects of interest, recommendations | Video summary (bonus) |
| 14 | `test_video_pipeline_with_opencv` | Encode mp4 → sample (dense for short clips) → analyse → index | Video frames |
| 15 | `test_video_night_rules_with_pinned_zone` | Clip at the Warehouse stamped 23:58 → CRITICAL restricted zone + loitering in seconds | Dynamic input / emergency |
| 16 | `test_text_parser_extracts_every_object` | Multiple objects per phrase, colours, makes, activities; "no activity" → nothing | Text frame descriptions |
| 17 | `test_text_script_formats_and_midnight_rollover` | All 4 accepted line formats; times roll past midnight | "Frame 1: … / Time: 00:01, Location: Gate" |
| 18 | `test_assignment_sample_outputs` | **Exact sample outputs from the brief**: "Blue Ford F150 spotted at Garage, 12:00", "Person … loitering at Main Gate, 00:01", "show all truck events" | Expected sample output |
| 19 | `test_battery_recharges_on_dock_between_sorties` | Long gaps recharge the drone; no false low-battery alerts | Telemetry realism |
| 20 | `test_agent_answers_brief_follow_up_questions` | "What objects were in the video?", "Did the F150 enter twice?" → **Yes**; "When was **it** last seen?"; "What happened **there**?" | Follow-up questions (bonus) |
| 21 | `test_conversation_memory_is_bounded_and_compresses` | Old turns compressed, entity tracking, pronoun resolution | Context management |
| 22 | `test_session_context_is_bounded` | LLM session digest stays small | Context management / scalability |
| 23 | `test_one_sentence_summary` | 1-sentence summary names the key subjects | Video summary (bonus) |
| 24 | `test_time_window_across_days_and_midnight` | "between 23:55 and 00:05" in a multi-day session; zone-scoped inventory ("what did you see at the garage?"); "how many people"; one-sentence summary on request | Agent robustness (found by unscripted questions) |
| 25 | `test_background_mission_runs_without_the_page` | Missions run in a worker thread: complete, one at a time, can be stopped | Dashboard keeps processing when you switch pages |
| 26 | `test_hf_vlm_describes_real_frame` *(opt-in)* | BLIP + YOLOS load and produce a description | VLM |

## Scenario tests (dynamic inputs)

| Scenario | Input | Expected | Result |
|---|---|---|---|
| Scripted night patrol | Simulated patrol, 30 frames, 23:30–00:25 | Repeat F150 (3rd visit, MEDIUM), loitering 00:01 (HIGH), fence climb 00:05 + door 00:07 (CRITICAL), staff ignored | ✅ (tests 9, 11) |
| Assignment text frames | `sample_data/text_frames.txt` (14 frames, 11:58 → 00:30) | Log lines in the brief's format, loitering 00:01, F150 entered twice, 7 high/critical alerts | ✅ (tests 18–20) |
| Real phone video, daytime | 4 s clip, start 14:00, Main Gate | No night alerts; loitering only if a person stays past the threshold | ✅ (manual) |
| Same video, night | Start 23:58, Main Gate | After-hours (HIGH) + loitering (HIGH) | ✅ (manual) |
| Same video, restricted zone | Start 23:58, Warehouse | restricted_zone **CRITICAL** | ✅ (manual + test 15) |
| Empty filters / no data | Detection Logs filter that matches nothing | Message shown, no crash | ✅ (fixed regression) |
| LLM failure | Invalid API key | Agent falls back to the offline planner, then stops retrying | ✅ (manual) |
| Large input | 50,000 frames | Indexed and queryable in milliseconds | ✅ (`docs/scalability.md`) |

## Emergency-response checks

Every alert carries a recommended action, and severity escalates with risk:

| Situation | Rule → severity | Recommended response |
|---|---|---|
| Person climbing the fence at night | perimeter_breach → CRITICAL | Escalate to security lead / police; track the subject with the drone until handover |
| Person inside the warehouse at night | restricted_zone → CRITICAL | Dispatch a guard immediately; lock down the zone and record continuous video |
| Person loitering at the gate at midnight | loitering → HIGH | Hold position over the subject, use the spotlight/speaker warning, notify the on-site guard |
| Unknown vehicle on its 4th visit at night | repeated_vehicle → HIGH | Capture the licence plate on the next pass and check the visitor log |
| Drone battery below 25 % | low_battery → MEDIUM | Return to dock; schedule backup coverage |

## Vision quality checks

* **Simulated / text frames:** objects come from ground truth or the text, so they are exact by
  construction. These runs test the logic, not perception.
* **OpenCV fallback** against scenario ground truth on synthetic frames: precision about 0.75, recall
  about 0.35. It misses dark clothing on dark ground.
* **Hugging Face BLIP + YOLOS** on a real 4 s phone clip of people in a car: captions such as "a woman
  driving a car with a man in the back seat". YOLOS found 1–4 people per frame (confidence 0.74–0.99)
  and the car. It runs at about 2–6 s per frame on CPU.
* **Claude VLM:** the structured-output path is implemented but not run here, because no API key was
  available.

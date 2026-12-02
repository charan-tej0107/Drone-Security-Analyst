"""Module 7 – Streamlit dashboard for the Drone Security Analyst Agent.

Run:  streamlit run app.py
"""
from __future__ import annotations

import tempfile
from datetime import datetime
from datetime import time as dt_time
from pathlib import Path

import pandas as pd
import streamlit as st

import config
import mission_runner
from database.db import get_db
from database.frame_indexer import FrameIndexer
from drone.text_frames import SAMPLE_SCRIPT
from models import SEVERITY_ORDER
from pipeline import default_start_time, run_demo
from ui import components as ui
from utils.summarizer import build_summary, narrative_summary, one_sentence_summary, summary_markdown

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()
db = get_db()

PAGES = {
    "Overview": ":material/dashboard:",
    "Live Monitoring": ":material/videocam:",
    "Detection Logs": ":material/list_alt:",
    "Security Alerts": ":material/notifications_active:",
    "Frame Search": ":material/image_search:",
    "AI Analyst": ":material/smart_toy:",
    "Video Summary": ":material/summarize:",
}

# --------------------------------------------------------------------------- first run: seed demo data
if db.latest_session_id() is None:
    with st.spinner("First launch – running the scripted night patrol to populate the dashboard…"):
        run_demo(db)


@st.cache_data(ttl=60, show_spinner=False)
def vision_backend_label() -> str:
    from vision.hf_analyzer import hf_available

    if config.VISION_BACKEND in ("opencv", "simulated", "hf"):
        return config.VISION_BACKEND
    if config.claude_available():
        return "Claude VLM"
    return "HF BLIP+YOLOS (video)" if hf_available() else "Simulated / OpenCV"


# a session created by a button/mission in the previous run becomes the selected one
if "_new_session" in st.session_state:
    st.session_state.session_id = st.session_state.pop("_new_session")

# --------------------------------------------------------------------------- background missions
def finish_mission_once(m: mission_runner.Mission) -> None:
    """When a background mission ends, select its session once and refresh the whole app."""
    if m.active or not m.session_id or st.session_state.get("_mission_done") == m.session_id:
        return
    st.session_state["_mission_done"] = m.session_id
    st.session_state["_new_session"] = m.session_id
    if m.status == "error":
        st.toast(f"Mission failed – {m.error}", icon="⚠️")
    else:
        st.toast(f"Mission {m.status} – session {m.session_id} ({m.done} frames, {m.n_alerts} alerts)", icon="✅")
    st.rerun(scope="app")


def _mission_status_body() -> None:
    m = mission_runner.current()
    if m is None:
        return
    if m.active:
        what = ("Loading vision models…" if m.status in ("starting", "loading")
                else f"Frame {m.done}/{m.total} · {m.n_alerts} alerts")
        st.markdown(f"<div class='panel' style='padding:10px 12px'><div class='panel-title'>Mission running</div>"
                    f"<div class='status-row'><span>{ui.esc(m.spec.label)}</span></div>"
                    f"<div class='status-row'><span>{ui.esc(what)}</span></div></div>", unsafe_allow_html=True)
        st.progress(m.progress)
        if st.button("■ Stop mission", width="stretch", key="stop_mission"):
            m.stop()
    finish_mission_once(m)


def mission_status() -> None:
    """Sidebar progress for a running mission; polls every 2 s only while one is active or unannounced."""
    m = mission_runner.current()
    pending = m is not None and (m.active or (m.session_id and st.session_state.get("_mission_done") != m.session_id))
    st.fragment(run_every=2.0 if pending else None)(_mission_status_body)()


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(
        "<div class='brand'><div class='logo'>🛰️</div><div><div class='n'>Drone Security Analyst</div>"
        f"<div class='s'>{ui.esc(config.SITE_NAME)}</div></div></div>", unsafe_allow_html=True)
    # deep links: ?page=AI%20Analyst opens that page (used for demos and screenshots)
    if "page" not in st.session_state and st.query_params.get("page") in PAGES:
        st.session_state.page = st.query_params["page"]
    page = st.radio("Navigate", list(PAGES), format_func=lambda p: f"{PAGES[p]}  {p}",
                    label_visibility="collapsed", key="page")
    st.markdown("<br>", unsafe_allow_html=True)
    sessions = db.sessions()
    labels = {r.session_id: f"{r.session_id} · {r.frames}f · {r.alerts}⚠" for r in sessions.itertuples()}
    if "session_id" not in st.session_state or st.session_state.session_id not in labels:
        st.session_state.session_id = db.latest_session_id()
    st.selectbox("Session", list(labels), format_func=lambda s: labels[s], key="session_id")
    sid = st.session_state.session_id
    stats = db.stats(sid)
    agent_backend = "Claude" if config.claude_available() and config.AGENT_BACKEND in ("auto", "claude") else \
        f"Ollama ({config.OLLAMA_MODEL})" if config.OLLAMA_MODEL and config.AGENT_BACKEND in ("auto", "ollama") \
        else "Offline planner"
    st.markdown(
        f"<div class='panel' style='padding:10px 12px'><div class='panel-title'>System</div>"
        f"<div class='status-row'><span><span class='dot' style='background:#22c55e'></span>Drone</span>"
        f"<b>DRONE-01</b></div>"
        f"<div class='status-row'><span>Vision</span><b>{ui.esc(vision_backend_label())}</b></div>"
        f"<div class='status-row'><span>Agent</span><b>{ui.esc(agent_backend)}</b></div>"
        f"<div class='status-row'><span>Database</span><b>SQLite · {len(sessions)} sessions</b></div></div>",
        unsafe_allow_html=True)
    mission_status()
    with st.expander("Data management"):
        if st.button("Run scripted patrol again", width="stretch"):
            st.session_state["_new_session"] = run_demo(db)
            st.rerun()
        if st.button("Clear all data", width="stretch"):
            db.clear()
            st.cache_data.clear()
            st.session_state.pop("session_id", None)
            st.rerun()


# --------------------------------------------------------------------------- data helpers
def load(session_id: str):
    return db.frames(session_id), db.objects(session_id), db.events(session_id), db.alerts(session_id)


def frame_alert_sev(alerts: pd.DataFrame) -> dict[int, str]:
    out: dict[int, str] = {}
    for r in alerts.itertuples():
        if SEVERITY_ORDER[r.severity] >= SEVERITY_ORDER.get(out.get(r.frame_id, "low"), 0):
            out[int(r.frame_id)] = r.severity
    return out


def frame_lookup(frames: pd.DataFrame) -> dict[int, dict]:
    return {int(r["frame_id"]): r for r in frames.to_dict("records")}


def threat_level(alerts: pd.DataFrame) -> str:
    return "NONE" if alerts.empty else max(alerts["severity"], key=lambda s: SEVERITY_ORDER[s]).upper()


# =========================================================================== pages
def page_overview() -> None:
    frames, objs, _events, alerts = load(sid)
    ui.page_header("Security Overview", f"{config.SITE_NAME} · session {sid}")
    if frames.empty:
        st.info("No frames in this session yet.")
        return
    tl = threat_level(alerts)
    tl_col = ui.SEV_COLOR.get(tl.lower(), ui.ACCENT)
    last = frames.iloc[-1]
    ui.kpi_row([
        ui.kpi("Frames analysed", stats["frames"], f"{ui.hm(stats['start'])} → {ui.hm(stats['end'])}", "▦"),
        ui.kpi("Objects tracked", stats["unique_objects"], f"{stats['detections']} detections", "◎", "#5b8def"),
        ui.kpi("Security events", stats["events"], "sightings · re-appearances · moves", "≋", "#a78bfa"),
        ui.kpi("Alerts", stats["alerts"], f"<span style='color:#fb7b3c'>{stats['high_alerts']} high/critical</span>"
               f" · {stats['open_alerts']} open", "⚠", "#fb7b3c"),
        ui.kpi("Threat level", tl, "highest alert severity", "◆", tl_col),
        ui.kpi("Drone battery", f"{last['battery_pct']:.0f}%",
               f"{last['drone_status']} · alt {last['altitude_m']:.0f} m",
               "⚡", "#22c55e"),
    ])
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    left, right = st.columns([2.15, 1])
    sev = frame_alert_sev(alerts)
    with left:
        st.markdown("<div class='panel-title'>Latest view per zone</div>", unsafe_allow_html=True)
        latest = frames.sort_values("ts").groupby("zone").tail(1).sort_values("ts", ascending=False).head(6)
        cols = st.columns(3)
        for i, f in enumerate(latest.to_dict("records")):
            with cols[i % 3]:
                st.markdown(ui.camera_tile(f, sev.get(int(f["frame_id"])), live=(i == 0)), unsafe_allow_html=True)
    with right:
        fl = frame_lookup(frames)
        rows = "".join(ui.alert_row(a, fl.get(int(a["frame_id"]), {}).get("annotated_path", ""))
                       for a in alerts.head(7).to_dict("records")) or "<div class='d'>No alerts.</div>"
        st.markdown(f"<div class='panel'><div class='panel-title'><span>Recent alerts</span>"
                    f"<span>{len(alerts)} total</span></div>{rows}</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1.6, 0.9, 1.1])
    with c1:
        st.markdown("<div class='panel-title'>Activity timeline · detections per 5 min, alert ticks</div>",
                    unsafe_allow_html=True)
        ch = ui.activity_chart(objs, alerts)
        if ch is not None:
            st.altair_chart(ch, width="stretch")
        else:
            st.caption("No detections in this session")
    with c2:
        st.markdown("<div class='panel-title'>Alert severity</div>", unsafe_allow_html=True)
        ch = ui.severity_donut(alerts)
        if ch is not None:
            st.altair_chart(ch, width="stretch")
        else:
            st.caption("No alerts")
    with c3:
        st.markdown("<div class='panel-title'>Site map · patrol path &amp; alert hotspots</div>",
                    unsafe_allow_html=True)
        st.markdown(ui.site_map_svg(frames, alerts, frames.iloc[-1].to_dict(), height=230), unsafe_allow_html=True)


def page_live() -> None:
    ui.page_header("Live Monitoring", "Run a patrol or process drone footage – frames are analysed, indexed and "
                                      "checked against security rules in real time.")
    with st.container():
        c1, c2, c3, c4 = st.columns([1.3, 1.6, 1, 1])
        source = c1.radio("Source", ["Simulated patrol", "Text frames", "Upload video", "Sample video"],
                          horizontal=False, help="Text frames = the assignment's format, e.g. "
                                                 "'Frame 1 | Time: 00:01 | Location: Gate | Blue truck at gate'")
        upload = None
        if source == "Upload video":
            upload = c2.file_uploader("Drone footage", type=["mp4", "avi", "mov", "mkv"])
        elif source == "Sample video":
            vids = sorted(config.SAMPLE_VIDEOS_DIR.glob("*.mp4"))
            c2.selectbox("Sample", vids, format_func=lambda p: p.name, key="sample_vid") if vids else \
                c2.warning("No sample videos – run `python scripts/make_sample_video.py`.")
        elif source == "Text frames":
            c2.text_area("Frames as text (one per line)", SAMPLE_SCRIPT, height=230, key="text_script")
        else:
            c2.markdown(f"<div class='panel' style='margin-top:26px'>Scripted night patrol over "
                        f"{len(config.ZONES)} zones starting {default_start_time():%H:%M} – includes a returning "
                        "vehicle, loitering and an intrusion attempt.</div>", unsafe_allow_html=True)
        speed = c3.slider("Playback delay (s)", 0.0, 1.5, 0.35, 0.05)
        backend = c4.selectbox("Vision backend", ["auto", "hf", "claude", "opencv", "simulated"],
                               help="auto: video → Claude VLM if ANTHROPIC_API_KEY is set, else local Hugging Face "
                                    "BLIP + YOLOS, else OpenCV · simulated patrol → scenario ground truth · "
                                    "text frames → text parser. hf = BLIP captions + YOLOS detection on CPU.")
        if source in ("Upload video", "Sample video"):
            st.markdown("<div class='panel-title' style='margin-top:6px'>Video mission settings</div>",
                        unsafe_allow_html=True)
            v1, v2, v3, v4 = st.columns(4)
            v1.time_input("Footage start time", dt_time(23, 58), key="v_start",
                          help="Timestamp of the first frame. Night-time rules apply between "
                               f"{config.RULES.night_start_hour}:00 and {config.RULES.night_end_hour}:00.")
            v2.selectbox("Drone position", ["Patrol all zones", *config.ZONES], index=1, key="v_zone",
                         help="A single clip is usually one view – pin the drone over the zone it shows. "
                              "Warehouse / Back Fence are restricted zones.")
            v3.number_input("Max seconds between frames", 0.2, 30.0, config.FRAME_SAMPLE_SECONDS, 0.1, key="every",
                            help="Short clips are sampled more densely automatically (at least 15 frames).")
            v4.number_input("Loitering after (seconds of footage)", 3, 600, 15, 1, key="v_loiter")
        current = mission_runner.current()
        go = st.button("▶  Start mission", type="primary", disabled=current is not None and current.active)
        st.caption("The mission runs in the background: you can switch pages while it processes; "
                   "progress shows in the sidebar.")

    def layout():
        feed_col, side_col = st.columns([1.75, 1])
        return feed_col, feed_col.empty(), feed_col.empty(), side_col.empty(), side_col.empty(), st.empty()

    def render(ph, rec_frame: dict, alerts_so_far: list, events_so_far: list, sess_alerts: pd.DataFrame,
               sess_frames: pd.DataFrame, live: bool) -> None:
        _, feed, _, tele, dets, ticker = ph
        sevs = [a["severity"] for a in alerts_so_far if a["frame_id"] == rec_frame["frame_id"]]
        top = max(sevs, key=lambda s: SEVERITY_ORDER[s]) if sevs else None
        feed.markdown(ui.camera_tile(rec_frame, top, live=live, width=960), unsafe_allow_html=True)
        objs = ui.objects_json(rec_frame)
        det_html = "".join(
            f"<div class='det'><span><span class='dot' style='background:{ui.CAT_COLOR.get(o['category'], '#94a3b8')}'>"
            f"</span>{ui.esc(o['label'])}</span>"
            f"<span class='mono' style='color:#7f909c'>{ui.esc(o.get('activity', ''))}"
            f" · {o['confidence']:.2f}</span></div>" for o in objs) or "<div class='det'>No objects</div>"
        tele.markdown(f"<div class='panel'><div class='panel-title'>Drone telemetry</div>"
                      f"{ui.telemetry_panel(rec_frame)}</div>", unsafe_allow_html=True)
        dets.markdown(f"<div class='panel'><div class='panel-title'>Detections in frame</div>{det_html}"
                      f"<div style='margin-top:12px'>{ui.site_map_svg(sess_frames, sess_alerts, rec_frame, 190)}"
                      f"</div></div>", unsafe_allow_html=True)
        items = sorted(
            [{"time": ui.hm(e["ts"]), "kind": "event", "text": e["description"], "frame_id": e["frame_id"],
              "ts": e["ts"]}
             for e in events_so_far] +
            [{"time": ui.hm(a["ts"]), "kind": a["severity"], "text": a["message"], "frame_id": a["frame_id"],
              "ts": a["ts"]}
             for a in alerts_so_far], key=lambda x: x["ts"], reverse=True)
        ticker.markdown(f"<div class='panel'><div class='panel-title'>Event &amp; alert log</div>"
                        f"{ui.timeline_html(items, 12)}</div>", unsafe_allow_html=True)

    if go:
        mode = {"Simulated patrol": "simulation", "Text frames": "text"}.get(source, "video")
        spec = mission_runner.MissionSpec(mode=mode, backend=backend, speed=speed, label=source)
        if mode == "text":
            spec.script = st.session_state.get("text_script", SAMPLE_SCRIPT)
        elif mode == "video":
            path = None
            if source == "Upload video" and upload is not None:
                path = Path(tempfile.gettempdir()) / f"dsa_{upload.name}"
                path.write_bytes(upload.getbuffer())
            elif source == "Sample video":
                path = st.session_state.get("sample_vid")
            if not path:
                st.warning("Choose a video first.")
                return
            zone_sel = st.session_state.get("v_zone", "Main Gate")
            spec.video_path = Path(path)
            spec.label = f"Video: {Path(path).name}"
            spec.start_time = datetime.combine(datetime.now().date(), st.session_state.get("v_start", dt_time(23, 58)))
            spec.every_seconds = float(st.session_state.get("every", config.FRAME_SAMPLE_SECONDS))
            spec.zone = None if zone_sel == "Patrol all zones" else zone_sel
            spec.loiter_seconds = float(st.session_state.get("v_loiter", 15))
        mission_runner.start_mission(spec, db)
        st.rerun()

    m = mission_runner.current()
    if m is not None and m.active:
        @st.fragment(run_every=1.0)
        def live_view() -> None:
            mm = mission_runner.current()
            ph = layout()
            if mm.status in ("starting", "loading") or mm.last_frame_id is None:
                ph[2].info("Loading vision models (the first Hugging Face load can take a few minutes)…"
                           if mm.spec.mode == "video" else "Preparing…")
            else:
                f = db.frame(mm.session_id, mm.last_frame_id)
                al, ev = db.alerts(mm.session_id), db.events(mm.session_id)
                if f:
                    render(ph, f, al.to_dict("records"), ev.to_dict("records"), al, db.frames(mm.session_id), True)
                ph[2].progress(mm.progress, text=f"Frame {mm.done}/{mm.total} · {mm.backend_name} · "
                                                 f"{mm.n_alerts} alerts")
            finish_mission_once(mm)

        live_view()
        return

    # replay mode: scrub through the selected session
    frames, _, events, alerts = load(sid)
    if frames.empty:
        return
    ph = layout()
    idx = ph[0].slider("Replay frame", 0, len(frames) - 1, len(frames) - 1, key="replay")
    f = frames.iloc[idx].to_dict()
    ts = f["ts"]
    a_list = [r for r in alerts.to_dict("records") if r["ts"] <= ts]
    e_list = [r for r in events.to_dict("records") if r["ts"] <= ts]
    render(ph, f, a_list, e_list, alerts[alerts["ts"] <= ts], frames.iloc[: idx + 1], False)


def page_logs() -> None:
    frames, objs, events, alerts = load(sid)
    ui.page_header("Detection Logs", "Every object the vision model reported, plus derived tracking events.")
    if objs.empty:
        st.info("No detections in this session.")
        return
    c1, c2, c3, c4 = st.columns(4)
    cats = c1.multiselect("Category", sorted(objs["category"].unique()))
    zones = c2.multiselect("Zone", sorted(objs["zone"].unique()))
    txt = c3.text_input("Label contains", placeholder="e.g. ford, hoodie")
    view = c4.radio("View", ["Tracked objects", "Events", "Raw detections"], horizontal=False)
    o = objs.copy()
    if cats:
        o = o[o["category"].isin(cats)]
    if zones:
        o = o[o["zone"].isin(zones)]
    if txt:
        o = o[o["label"].str.contains(txt, case=False, regex=False) |
              o["make"].str.contains(txt, case=False, regex=False)]

    if o.empty and view != "Events":
        st.info("No detections match these filters in this session – try removing a category, zone or label filter.")
    elif view == "Tracked objects":
        auth = set(config.RULES.authorized_signatures)
        rows = []
        for sig, g in o.groupby("signature"):
            ts = pd.to_datetime(g["ts"]).sort_values()
            rows.append({"Object": g["label"].iloc[-1], "Category": g["category"].iloc[0],
                         "Sightings": int(g["frame_id"].nunique()),
                         "Visits": int(1 + (ts.diff() > pd.Timedelta(minutes=8)).sum()),
                         "First seen": ts.iloc[0].strftime("%H:%M"), "Last seen": ts.iloc[-1].strftime("%H:%M"),
                         "Zones": ", ".join(sorted(g["zone"].unique())),
                         "Alerts": int((alerts["signature"] == sig).sum()) if not alerts.empty else 0,
                         "Authorised": "✓" if sig in auth else "", "Signature": sig})
        df = pd.DataFrame(rows).sort_values(["Alerts", "Sightings"], ascending=False)
        st.dataframe(df, width="stretch", hide_index=True, column_config={
            "Sightings": st.column_config.ProgressColumn("Sightings", format="%d", min_value=0,
                                                         max_value=int(df["Sightings"].max())),
            "Alerts": st.column_config.NumberColumn("Alerts", format="%d ⚠")})
    elif view == "Events":
        e = events.copy()
        if cats:
            e = e[e["category"].isin(cats)]
        if zones:
            e = e[e["zone"].isin(zones)]
        if txt:
            e = e[e["label"].str.contains(txt, case=False, regex=False)]
        e["time"] = pd.to_datetime(e["ts"]).dt.strftime("%H:%M:%S")
        st.dataframe(e[["time", "event_type", "zone", "label", "description", "sighting_count", "frame_id"]],
                     width="stretch", hide_index=True)
    else:
        o = o.assign(time=pd.to_datetime(o["ts"]).dt.strftime("%H:%M:%S"))
        st.dataframe(o[["time", "frame_id", "zone", "category", "label", "color", "make", "activity", "confidence"]],
                     width="stretch", hide_index=True,
                     column_config={"confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0,
                                                                                  max_value=1)})
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown("<div class='panel-title'>Detections &amp; alerts by zone</div>", unsafe_allow_html=True)
        ch = ui.zone_bars(frames, alerts)
        if ch is not None:
            st.altair_chart(ch, width="stretch")
    with c2:
        st.markdown("<div class='panel-title'>Drone battery over mission</div>", unsafe_allow_html=True)
        ch = ui.battery_chart(frames)
        if ch is not None:
            st.altair_chart(ch, width="stretch")
    st.download_button("Download frame index (CSV)", frames.drop(columns=["objects_json"]).to_csv(index=False),
                       f"frames_{sid}.csv", "text/csv")


def page_alerts() -> None:
    frames, _, _, alerts = load(sid)
    ui.page_header("Security Alerts", "Rule-based alerts with severity, evidence frame and recommended response.")
    if alerts.empty:
        st.success("No alerts raised in this session.")
        return
    counts = alerts["severity"].value_counts()
    ui.kpi_row([ui.kpi(s.title(), int(counts.get(s, 0)), "", "●", ui.SEV_COLOR[s])
                for s in ("critical", "high", "medium", "low")])
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([2, 2, 1])
    levels = ["critical", "high", "medium", "low"]
    sev = c1.multiselect("Severity", levels, default=levels)
    rules = c2.multiselect("Rule", sorted(alerts["rule"].unique()))
    only_open = c3.toggle("Open only", False)
    a = alerts[alerts["severity"].isin(sev)]
    if rules:
        a = a[a["rule"].isin(rules)]
    if only_open:
        a = a[a["acknowledged"] == 0]
    a = a.assign(rank=a["severity"].map(SEVERITY_ORDER)).sort_values(["rank", "ts"], ascending=[False, False])
    fl = frame_lookup(frames)
    for r in a.to_dict("records"):
        f = fl.get(int(r["frame_id"]), {})
        col = ui.SEV_COLOR[r["severity"]]
        with st.container(border=True):
            c_img, c_txt, c_act = st.columns([1.1, 3, 0.9])
            if f.get("annotated_path"):
                c_img.markdown(ui.img_html(f["annotated_path"]), unsafe_allow_html=True)
            c_txt.markdown(
                f"{ui.sev_chip(r['severity'])} &nbsp; "
                f"<b style='color:#eef4f7'>{ui.esc(r['rule'].replace('_', ' ').title())}"
                f"</b> &nbsp; <span class='mono' style='color:#7f909c'>{ui.hm(r['ts'], True)} · {ui.esc(r['zone'])} · "
                f"frame #{r['frame_id']}</span><br><span style='font-size:.95rem'>{ui.esc(r['message'])}</span><br>"
                f"<span style='color:{col};font-size:.85rem'>➜ {ui.esc(r['recommendation'])}</span>",
                unsafe_allow_html=True)
            acked = bool(r["acknowledged"])
            if c_act.button("Reopen" if acked else "Acknowledge", key=f"ack{r['id']}", width="stretch"):
                db.acknowledge_alert(int(r["id"]), not acked)
                st.rerun()
            if acked:
                c_act.caption("✓ acknowledged")


def page_search() -> None:
    frames, _, _, _ = load(sid)
    ui.page_header("Frame Search", "Query the indexed frames by description, object, colour, zone or time.")
    c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1.2])
    q = c1.text_input("Search", placeholder="e.g. blue truck at gate, person climbing, dog")
    cat = c2.selectbox("Category", ["", "person", "vehicle", "animal"], format_func=lambda x: x or "Any")
    color = c3.selectbox("Colour", ["", "blue", "black", "white", "silver", "navy", "orange", "brown"],
                         format_func=lambda x: x or "Any")
    zone = c4.selectbox("Zone", ["", *config.ZONES], format_func=lambda x: x or "Any")
    all_sessions = st.toggle("Search all sessions", False)
    tr = None
    if not frames.empty:
        t0, t1 = pd.to_datetime(frames["ts"].min()).to_pydatetime(), pd.to_datetime(frames["ts"].max()).to_pydatetime()
        if t1 > t0:
            tr = st.slider("Time range", t0, t1, (t0, t1), format="HH:mm")
    res = FrameIndexer(db).search(q, cat, color, zone, tr[0] if tr else None, tr[1] if tr else None,
                                  None if all_sessions else sid)
    st.markdown(f"<div class='panel-title'>{len(res)} matching frames</div>", unsafe_allow_html=True)
    if res.empty:
        st.caption("No frames match. Try fewer words or remove filters.")
        return
    alerts = db.alerts(None if all_sessions else sid)
    sev = frame_alert_sev(alerts) if not all_sessions else {}
    cols = st.columns(4)
    for i, f in enumerate(res.head(48).to_dict("records")):
        with cols[i % 4]:
            st.markdown(ui.camera_tile(f, sev.get(int(f["frame_id"]))), unsafe_allow_html=True)


SUGGESTIONS = [
    "Show all truck events recorded today",
    "What objects were in the video?",
    "Did the blue Ford F150 enter twice today?",
    "Was anyone loitering near the main gate?",
    "Any critical alerts after midnight?",
    "What should security do next?",
]


def page_agent() -> None:
    ui.page_header("AI Security Analyst", "Ask questions about the surveillance history – answers are grounded in "
                                          "the indexed frames, events and alerts via LangChain tools.")
    key = f"agent_{sid}"
    if key not in st.session_state:
        from agent.security_agent import SecurityAnalystAgent  # LangChain loads only when the analyst opens

        st.session_state[key] = SecurityAnalystAgent(db, sid)
        st.session_state[f"chat_{sid}"] = []
    agent = st.session_state[key]
    chat: list = st.session_state[f"chat_{sid}"]
    frames = db.frames(sid)
    fl = frame_lookup(frames)

    cols = st.columns(3)
    clicked = None
    for i, s in enumerate(SUGGESTIONS):
        if cols[i % 3].button(s, key=f"sug{i}", width="stretch"):
            clicked = s

    for m in chat:
        with st.chat_message(m["role"], avatar="🧑‍✈️" if m["role"] == "user" else "🛰️"):
            st.markdown(m["content"])
            if m.get("frames"):
                fc = st.columns(min(4, len(m["frames"])))
                for j, fid in enumerate(m["frames"][:4]):
                    if fid in fl:
                        fc[j].markdown(ui.img_html(fl[fid]["annotated_path"], f"#{fid} · {fl[fid]['zone']} · "
                                                   f"{ui.hm(fl[fid]['ts'])}"), unsafe_allow_html=True)
            if m.get("calls"):
                with st.expander(f"Reasoning trace · {m['backend']} · {len(m['calls'])} tool call(s)"):
                    for n in m.get("notes") or []:
                        st.markdown(f"🧠 follow-up resolved: {n}")
                    for c in m["calls"]:
                        st.markdown(f"`{c['tool']}({', '.join(f'{k}={v!r}' for k, v in c['args'].items() if v)})`")

    q = st.chat_input("Ask the analyst… e.g. 'list people seen between 23:55 and 00:10'") or clicked
    if not q and not chat and st.query_params.get("ask"):  # deep link: ?page=AI%20Analyst&ask=...
        q = st.query_params["ask"]
    if q:
        chat.append({"role": "user", "content": q})
        with st.spinner("Analysing surveillance records…"):
            ans = agent.ask(q)
        chat.append({"role": "assistant", "content": ans.text, "frames": ans.frame_ids, "calls": ans.tool_calls,
                     "notes": ans.context_notes,
                     "backend": ans.backend})
        st.rerun()
    if chat and st.button("Clear conversation"):
        st.session_state.pop(key, None)
        st.rerun()


def page_summary() -> None:
    frames, _, _, alerts = load(sid)
    ui.page_header("Video Summary", "Automatic digest of the monitoring session for shift handover.")
    s = build_summary(db, sid)
    if s.get("empty"):
        st.info("Nothing to summarise yet.")
        return
    tl = s["threat_level"]
    st.markdown(f"<div class='panel' style='border-color:{ui.SEV_COLOR.get(tl, ui.BORDER)}66'>"
                f"<div class='panel-title'><span>Session digest</span>{ui.sev_chip(tl) if tl != 'none' else ''}</div>"
                f"<div style='font-size:1.08rem;color:#eef4f7'>{ui.esc(one_sentence_summary(s))}</div>"
                f"<div style='color:#7f909c;font-size:.85rem;margin-top:6px'>{ui.esc(s['headline'])}</div></div>",
                unsafe_allow_html=True)
    if config.claude_available():
        if st.button("Generate AI briefing (Claude)"):
            import anthropic  # installed: claude_available() checked it

            with st.spinner("Writing briefing…"):
                try:
                    st.session_state[f"brief_{sid}"] = narrative_summary(s)
                except anthropic.APIError as e:  # auth, rate limit, network, server errors
                    st.error(f"Briefing failed: {e}")
        if st.session_state.get(f"brief_{sid}"):
            st.markdown(f"<div class='panel'><div class='panel-title'>AI briefing</div>"
                        f"{ui.esc(st.session_state[f'brief_{sid}'])}</div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.markdown("<div class='panel-title'>Key moments</div>", unsafe_allow_html=True)
        fl = frame_lookup(frames)
        key_frames = []
        for a in s["key_alerts"]:
            if a["frame_id"] not in key_frames:
                key_frames.append(a["frame_id"])
        sev = frame_alert_sev(alerts)
        kc = st.columns(2)
        for i, fid in enumerate(key_frames[:4]):
            with kc[i % 2]:
                st.markdown(ui.camera_tile(fl[fid], sev.get(fid)), unsafe_allow_html=True)
        st.markdown("<div class='panel-title'>Objects of interest</div>", unsafe_allow_html=True)
        oi = pd.DataFrame(s["objects_of_interest"])
        if not oi.empty:
            oi["zones"] = oi["zones"].apply(", ".join)
            oi["authorized"] = oi["authorized"].map({True: "✓", False: ""})
            st.dataframe(oi[["object", "category", "sightings", "visits", "first", "last", "zones", "alerts",
                             "authorized"]], hide_index=True, width="stretch")
        st.markdown("<div class='panel-title'>Recommended actions</div>", unsafe_allow_html=True)
        for r in s["recommendations"]:
            st.markdown(f"{ui.sev_chip(r['severity'])} &nbsp;**{r['rule'].replace('_', ' ').title()}** "
                        f"({r['count']}×) — {ui.esc(r['action'])}", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='panel'><div class='panel-title'>Session timeline</div>"
                    f"<div style='max-height:820px;overflow:auto'>{ui.timeline_html(s['timeline'], 80)}</div></div>",
                    unsafe_allow_html=True)
    report = f"# Surveillance summary – {sid}\n\n" + summary_markdown(s) + "\n\n## Timeline\n\n" + "\n".join(
        f"- {t['time']} [{t['kind']}] {t['text']}" for t in s["timeline"])
    st.download_button("Download report (Markdown)", report, f"summary_{sid}.md", "text/markdown")


{
    "Overview": page_overview, "Live Monitoring": page_live, "Detection Logs": page_logs,
    "Security Alerts": page_alerts, "Frame Search": page_search, "AI Analyst": page_agent,
    "Video Summary": page_summary,
}[page]()

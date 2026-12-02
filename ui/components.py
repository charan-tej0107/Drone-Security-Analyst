"""HTML / chart building blocks for the dark security-operations dashboard."""
from __future__ import annotations

import base64
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import altair as alt
import cv2
import pandas as pd
import streamlit as st

import config

# --------------------------------------------------------------------------- palette
BG = "#0a0f14"
PANEL = "#0f171e"
PANEL_2 = "#131d26"
BORDER = "#1d2b36"
TEXT = "#d7e1e8"
MUTED = "#7f909c"
ACCENT = "#2dd4bf"
SEV_COLOR = {"low": "#2dd4bf", "medium": "#f5b83d", "high": "#fb7b3c", "critical": "#ef4444", "event": "#5b8def"}
CAT_COLOR = {"person": "#f5b83d", "vehicle": "#5b8def", "animal": "#a78bfa", "object": "#94a3b8"}

CSS = f"""
<style>
@
  import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stText {{ font-family: 'Inter', system-ui, sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 70% -10%, #10202a 0%, {BG} 55%); color: {TEXT}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px; }}
section[data-testid="stSidebar"] {{ background: #080c10; border-right: 1px solid {BORDER}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
h1, h2, h3, h4 {{ color: #eef4f7; letter-spacing: -0.01em; }}
h1 {{ font-weight: 600; font-size: 1.75rem !important; }}
/* sidebar nav radio -> menu */
section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
  padding: 9px 12px; border-radius: 8px; margin-bottom: 2px; border-left: 3px solid transparent;
  transition: background .15s; width: 100%;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{ background: #0f1a22; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
  background: linear-gradient(90deg, rgba(45,212,191,.14), rgba(45,212,191,.02)); border-left-color: {ACCENT};
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{ display: none; }}
section[data-testid="stSidebar"] div[role="radiogroup"] p {{ font-size: .92rem; color: {TEXT}; }}
/* panels */
.panel {{ background: linear-gradient(180deg, {PANEL_2}, {PANEL}); border: 1px solid {BORDER}; border-radius: 12px;
  padding: 14px 16px; margin-bottom: 14px; }}
.panel-title {{ font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; color: {MUTED};
  margin-bottom: 10px; display:flex; justify-content:space-between; align-items:center; }}
.kpi {{ background: linear-gradient(180deg, {PANEL_2}, {PANEL}); border: 1px solid {BORDER}; border-radius: 12px;
  padding: 14px 16px; position: relative; overflow: hidden; height: 100%; }}
.kpi .lbl {{ color: {MUTED}; font-size: .78rem; letter-spacing: .02em; }}
.kpi .val {{ font-size: 1.85rem; font-weight: 600; color: #f1f6f9; margin-top: 4px; line-height: 1.1;
  font-variant-numeric: tabular-nums; }}
.kpi .sub {{ font-size: .74rem; color: {MUTED}; margin-top: 4px; }}
.kpi .ico {{ position:absolute; right: 14px; top: 14px; width: 30px; height: 30px; border-radius: 8px;
  display:flex; align-items:center; justify-content:center; font-size: 15px; }}
.kpi .bar {{ position:absolute; left:0; bottom:0; height:3px; }}
/* camera tiles */
.cam {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; overflow: hidden; margin-bottom: 12px; }}
.cam.alert {{ border-color: rgba(239,68,68,.65);
  box-shadow: 0 0 0 1px rgba(239,68,68,.25), 0 0 18px rgba(239,68,68,.15); }}
.cam .hd {{ display:flex; justify-content:space-between; align-items:center; padding: 7px 10px; font-size: .8rem; }}
.cam .hd .z {{ color: #e8eff3; font-weight: 600; }}
.cam .hd .t {{ color: {MUTED}; font-family: 'JetBrains Mono', monospace; font-size: .72rem; }}
.cam img {{ width: 100% !important; max-width: none !important; display:block; }}
.cam .ft {{ padding: 6px 10px 8px; font-size: .74rem; color: {MUTED}; white-space: nowrap;
  overflow:hidden; text-overflow: ellipsis; }}
.live {{ display:inline-flex; align-items:center; gap:5px; font-size:.66rem; font-weight:700; color:#fca5a5;
  background: rgba(239,68,68,.12); border:1px solid rgba(239,68,68,.35); padding:1px 7px; border-radius: 999px; }}
.live::before {{ content:''; width:6px; height:6px; border-radius:50%; background:#ef4444;
  animation: pulse 1.4s infinite; }}
@keyframes pulse {{ 0% {{ opacity: 1 }} 50% {{ opacity: .25 }} 100% {{ opacity: 1 }} }}
/* alert rows */
.al {{ display:flex; gap: 10px; padding: 9px 10px; border-radius: 8px; background: {PANEL_2}; margin-bottom: 7px;
  border-left: 3px solid; align-items: center; }}
.al img {{ width: 74px; height: 42px; object-fit: cover; border-radius: 5px; flex-shrink: 0; }}
.al .m {{ flex:1; min-width:0; }}
.al .r {{ font-size: .82rem; color: #eef4f7; font-weight: 600; white-space:nowrap; overflow:hidden;
  text-overflow:ellipsis; }}
.al .d {{ font-size: .74rem; color: {MUTED}; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.al .s {{ font-family:'JetBrains Mono',monospace; font-size:.7rem; color:{MUTED}; text-align:right; flex-shrink:0; }}
.chip {{ display:inline-block; font-size:.66rem; font-weight:700; letter-spacing:.05em; padding: 2px 8px;
  border-radius: 999px; text-transform: uppercase; }}
/* timeline */
.tl {{ position: relative; padding-left: 20px; }}
.tl::before {{ content:''; position:absolute; left:6px; top:4px; bottom:4px; width:2px; background:{BORDER}; }}
.tl .it {{ position:relative; margin-bottom: 11px; }}
.tl .it::before {{ content:''; position:absolute; left:-19px; top:4px; width:10px; height:10px; border-radius:50%;
  background: var(--c); box-shadow: 0 0 0 3px {BG}; }}
.tl .tm {{ font-family:'JetBrains Mono',monospace; font-size:.72rem; color:{MUTED}; }}
.tl .tx {{ font-size:.84rem; color:{TEXT}; }}
/* telemetry */
.tele {{ display:grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
.tele .c {{ background:{PANEL_2}; border:1px solid {BORDER}; border-radius:8px; padding:8px 10px; }}
.tele .k {{ font-size:.68rem; color:{MUTED}; text-transform:uppercase; letter-spacing:.06em; }}
.tele .v {{ font-family:'JetBrains Mono',monospace; font-size:1.02rem; color:#eef4f7; }}
.batt {{ height:6px; background:#1b2730; border-radius:4px; overflow:hidden; margin-top:5px; }}
.batt > div {{ height:100%; }}
.det {{ display:flex; justify-content:space-between; font-size:.82rem; padding:6px 0;
  border-bottom:1px dashed {BORDER}; }}
.brand {{ display:flex; gap:10px; align-items:center; padding: 4px 4px 14px;
  border-bottom:1px solid {BORDER}; margin-bottom: 12px; }}
.brand .logo {{ width:34px; height:34px; border-radius:9px; background: linear-gradient(135deg, #14b8a6, #0e7490);
  display:flex; align-items:center; justify-content:center; font-size:18px; }}
.brand .n {{ font-weight:700; color:#eef4f7; font-size:.98rem; line-height:1.1; }}
.brand .s {{ color:{MUTED}; font-size:.72rem; }}
.status-row {{ display:flex; justify-content:space-between; font-size:.78rem; padding: 3px 0; color:{MUTED}; }}
.status-row b {{ color:{TEXT}; font-weight:500; }}
.dot {{ display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:6px; }}
.page-sub {{ color:{MUTED}; margin-top:-10px; margin-bottom: 16px; font-size:.9rem; }}
div[data-testid="stChatMessage"] {{ background: {PANEL}; border:1px solid {BORDER}; border-radius: 12px; }}
.stButton > button {{ border-radius: 8px; border:1px solid {BORDER}; background:{PANEL_2}; color:{TEXT}; }}
.stButton > button:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}
.stButton > button[kind="primary"] {{ background: linear-gradient(135deg,#14b8a6,#0e7490);
  border: none; color: white; }}
div[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:10px; }}
.mono {{ font-family:'JetBrains Mono',monospace; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- images
@st.cache_data(show_spinner=False, max_entries=600)
def thumb_b64(path: str, width: int = 480) -> str:
    if not path or not Path(path).exists():
        return ""
    img = cv2.imread(path)
    if img is None:
        return ""
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def esc(s) -> str:
    return html.escape(str(s if s is not None else ""))


def hm(ts: str, sec: bool = False) -> str:
    try:
        return datetime.fromisoformat(ts).strftime("%H:%M:%S" if sec else "%H:%M")
    except (TypeError, ValueError):
        return str(ts)


# --------------------------------------------------------------------------- widgets
def page_header(title: str, sub: str = "") -> None:
    st.markdown(f"# {esc(title)}", unsafe_allow_html=True)
    if sub:
        st.markdown(f"<div class='page-sub'>{esc(sub)}</div>", unsafe_allow_html=True)


def kpi(label: str, value, sub: str = "", icon: str = "", color: str = ACCENT) -> str:
    return (f"<div class='kpi'><div class='lbl'>{esc(label)}</div><div class='val'>{esc(value)}</div>"
            f"<div class='sub'>{sub}</div><div class='ico' style='background:{color}22;color:{color}'>{icon}</div>"
            f"<div class='bar' style='width:100%;background:linear-gradient(90deg,{color}88,transparent)'></div></div>")


def kpi_row(items: list[str]) -> None:
    cols = st.columns(len(items))
    for c, h in zip(cols, items, strict=True):
        c.markdown(h, unsafe_allow_html=True)


def chip(text: str, color: str) -> str:
    style = f"background:{color}22;color:{color};border:1px solid {color}55"
    return f"<span class='chip' style='{style}'>{esc(text)}</span>"


def sev_chip(sev: str) -> str:
    return chip(sev, SEV_COLOR.get(sev, MUTED))


def img_html(path: str, caption: str = "", width: int = 480) -> str:
    cap = f"<div style='font-size:.72rem;color:{MUTED};margin-top:4px'>{esc(caption)}</div>" if caption else ""
    return (f"<img src='{thumb_b64(path, width)}' style='width:100%;border-radius:8px;border:1px solid {BORDER}'/>"
            f"{cap}")


def camera_tile(frame: dict, alert_sev: Optional[str] = None, live: bool = False, annotated: bool = True,
                width: int = 480) -> str:
    src = thumb_b64(frame.get("annotated_path") if annotated else frame.get("image_path"), width)
    cls = "cam alert" if alert_sev in ("high", "critical") else "cam"
    badge = "<span class='live'>LIVE</span>" if live else (sev_chip(alert_sev) if alert_sev else "")
    return (f"<div class='{cls}'><div class='hd'><span class='z'>{esc(frame['zone'])}</span>"
            f"<span>{badge} <span class='t'>{hm(frame['ts'], True)} · #{int(frame['frame_id'])}</span></span></div>"
            f"<img src='{src}'/><div class='ft' title='{esc(frame['description'])}'>"
            f"{esc(frame['description'])}</div></div>")


def alert_row(a: dict, frame_path: str = "") -> str:
    col = SEV_COLOR.get(a["severity"], MUTED)
    img = f"<img src='{thumb_b64(frame_path, 200)}'/>" if frame_path else ""
    title = a["rule"].replace("_", " ").title()
    return (f"<div class='al' style='border-left-color:{col}'>{img}<div class='m'><div class='r'>{esc(title)}</div>"
            f"<div class='d' title='{esc(a['message'])}'>{esc(a['message'])}</div></div>"
            f"<div class='s'>{hm(a['ts'])}<br>{sev_chip(a['severity'])}</div></div>")


def timeline_html(items: Iterable[dict], limit: int = 40) -> str:
    rows = []
    for it in list(items)[:limit]:
        c = SEV_COLOR.get(it.get("kind", "event"), SEV_COLOR["event"])
        rows.append(f"<div class='it' style='--c:{c}'><div class='tm'>{esc(it['time'])} · frame #{it['frame_id']}"
                    f"{' · ' + it['kind'].upper() if it.get('kind') != 'event' else ''}</div>"
                    f"<div class='tx'>{esc(it['text'])}</div></div>")
    return "<div class='tl'>" + "".join(rows) + "</div>"


def telemetry_panel(f: dict) -> str:
    bat = float(f.get("battery_pct") or 0)
    bc = "#22c55e" if bat > 50 else "#f5b83d" if bat > 25 else "#ef4444"
    cells = [
        ("Status", f.get("drone_status", "-")), ("Zone", f["zone"]),
        ("Altitude", f"{f['altitude_m']:.1f} m"), ("Speed", f"{f['speed_mps']:.1f} m/s"),
        ("Heading", f"{f['heading_deg']:05.1f}°"), ("Time", hm(f["ts"], True)),
        ("Lat", f"{f['lat']:.5f}"), ("Lon", f"{f['lon']:.5f}"),
    ]
    body = "".join(f"<div class='c'><div class='k'>{k}</div><div class='v'>{esc(v)}</div></div>" for k, v in cells)
    body += (f"<div class='c' style='grid-column: span 2'><div class='k'>Battery</div>"
             f"<div class='v'>{bat:.1f}%</div><div class='batt'>"
             f"<div style='width:{bat}%;background:{bc}'></div></div></div>")
    return f"<div class='tele'>{body}</div>"


# --------------------------------------------------------------------------- site map (SVG)
def site_map_svg(frames: pd.DataFrame, alerts: pd.DataFrame, current: Optional[dict] = None, height: int = 260) -> str:
    W, H = 200, 140

    def fy(y):  # flip y so north is up
        return H - y

    parts = [f"<svg viewBox='-6 -6 {W + 12} {H + 12}' style='width:100%;height:{height}px' xmlns='http://www.w3.org/2000/svg'>",
             "<defs><pattern id='g' width='10' height='10' patternUnits='userSpaceOnUse'>"
             "<path d='M10 0H0V10' fill='none' stroke='#15212a' stroke-width='.4'/></pattern>"
             "<radialGradient id='pg'><stop offset='0' stop-color='#ef4444' stop-opacity='.55'/>"
             "<stop offset='1' stop-color='#ef4444' stop-opacity='0'/></radialGradient></defs>",
             f"<rect x='0' y='0' width='{W}' height='{H}' fill='url(#g)' stroke='#2a3a46' stroke-width='.8' rx='3'/>"]
    sev_by_zone: dict[str, str] = {}
    cnt_by_zone: dict[str, int] = {}
    order = {"low": 0, "medium": 1, "high": 2, "critical": 3}
    if alerts is not None and not alerts.empty:
        for r in alerts.itertuples():
            cnt_by_zone[r.zone] = cnt_by_zone.get(r.zone, 0) + 1
            if order[r.severity] >= order.get(sev_by_zone.get(r.zone, "low"), -1):
                sev_by_zone[r.zone] = r.severity
    for z in config.ZONES.values():
        stroke = "#ef444488" if z.restricted else "#2dd4bf55"
        dash = "stroke-dasharray='3 2'" if z.restricted else ""
        fill = "#ef44440d" if z.restricted else "#2dd4bf0a"
        parts.append(f"<rect x='{z.x}' y='{fy(z.y + z.h)}' width='{z.w}' height='{z.h}' rx='2' fill='{fill}' "
                     f"stroke='{stroke}' stroke-width='.7' {dash}/>")
        parts.append(f"<text x='{z.x + 2}' y='{fy(z.y + z.h) + 6}' font-size='4.2' fill='#8fa3b0' "
                     f"font-family='Inter,sans-serif'>{esc(z.name.upper())}</text>")
    if frames is not None and not frames.empty:
        pts = " ".join(f"{x:.1f},{fy(y):.1f}" for x, y in zip(frames["x"], frames["y"], strict=True))
        parts.append(f"<polyline points='{config.DOCK_POSITION[0]},{fy(config.DOCK_POSITION[1])} {pts}' fill='none' "
                     "stroke='#5b8def' stroke-width='.6' stroke-dasharray='1.5 1.2' opacity='.7'/>")
    dx, dy = config.DOCK_POSITION
    parts.append(f"<rect x='{dx - 3}' y='{fy(dy) - 3}' width='6' height='6' rx='1' fill='#0e7490' "
                 "stroke='#2dd4bf' stroke-width='.5'/>"
                 f"<text x='{dx + 4}' y='{fy(dy) + 1.5}' font-size='3.6' fill='#7f909c'>DOCK</text>")
    for zn, sev in sev_by_zone.items():
        z = config.ZONES.get(zn)
        if not z:
            continue
        cx, cy = z.center
        c = SEV_COLOR[sev]
        parts.append(f"<circle cx='{cx}' cy='{fy(cy)}' r='9' fill='{c}' opacity='.18'>"
                     "<animate attributeName='r' values='5;11;5' dur='2s' repeatCount='indefinite'/>"
                     "<animate attributeName='opacity' values='.35;0;.35' dur='2s' repeatCount='indefinite'/></circle>"
                     f"<circle cx='{cx}' cy='{fy(cy)}' r='4.2' fill='{c}' stroke='#0a0f14' stroke-width='.8'/>"
                     f"<text x='{cx}' y='{fy(cy) + 1.5}' font-size='4' text-anchor='middle' fill='#0a0f14' "
                     f"font-weight='700'>{cnt_by_zone[zn]}</text>")
    if current:
        x, y = float(current["x"]), float(current["y"])
        parts.append(f"<g transform='translate({x},{fy(y)})'><circle r='6' fill='#5b8def' opacity='.2'>"
                     "<animate attributeName='r' values='3;8;3' dur='1.6s' repeatCount='indefinite'/></circle>"
                     "<path d='M0,-4 L3,3 L0,1.6 L-3,3 Z' fill='#93b4ff' "
                     f"transform='rotate({float(current.get('heading_deg') or 0)})'/></g>")
    parts.append("</svg>")
    return "".join(parts)


# --------------------------------------------------------------------------- charts
def _dark(chart: alt.Chart, height: int) -> alt.Chart:
    return (chart.properties(height=height, background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#16222b", domainColor=BORDER,
                            tickColor=BORDER, labelFont="Inter", titleFont="Inter", labelFontSize=11)
            .configure_legend(labelColor=TEXT, titleColor=MUTED, labelFont="Inter", orient="top", title=None))


def activity_chart(objs: pd.DataFrame, alerts: pd.DataFrame, height: int = 220) -> Optional[alt.Chart]:
    if objs.empty:
        return None
    o = objs.copy()
    o["t"] = pd.to_datetime(o["ts"]).dt.floor("5min")
    agg = o.groupby(["t", "category"]).size().reset_index(name="detections")
    cats = [c for c in CAT_COLOR if c in agg["category"].unique()]
    bars = alt.Chart(agg).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2, width={"band": 0.75}).encode(
        x=alt.X("t:T", title=None, axis=alt.Axis(format="%H:%M")),
        y=alt.Y("detections:Q", title="detections", stack=True),
        color=alt.Color("category:N", scale=alt.Scale(domain=cats, range=[CAT_COLOR[c] for c in cats])),
        tooltip=[alt.Tooltip("t:T", format="%H:%M", title="window"), "category", "detections"],
    )
    layers = [bars]
    if not alerts.empty:
        a = alerts.copy()
        a["t"] = pd.to_datetime(a["ts"])
        sev = ["low", "medium", "high", "critical"]
        rules = alt.Chart(a).mark_tick(thickness=2, size=14, opacity=.9).encode(
            x="t:T", y=alt.value(6),
            color=alt.Color("severity:N", scale=alt.Scale(domain=sev, range=[SEV_COLOR[s] for s in sev]), legend=None),
            tooltip=[alt.Tooltip("t:T", format="%H:%M"), "severity", "rule", "message"],
        )
        layers.append(rules)
    return _dark(alt.layer(*layers).resolve_scale(color="independent"), height)


def severity_donut(alerts: pd.DataFrame, height: int = 200) -> Optional[alt.Chart]:
    if alerts.empty:
        return None
    sev = ["low", "medium", "high", "critical"]
    d = alerts["severity"].value_counts().reindex(sev).fillna(0).reset_index()
    d.columns = ["severity", "count"]
    d = d[d["count"] > 0]
    base = alt.Chart(d).encode(
        theta=alt.Theta("count:Q", stack=True),
        color=alt.Color("severity:N", scale=alt.Scale(domain=sev, range=[SEV_COLOR[s] for s in sev]),
                        sort=sev, legend=alt.Legend(orient="right", title=None)),
        tooltip=["severity", "count"],
    )
    arc = base.mark_arc(innerRadius=52, outerRadius=78, cornerRadius=3, padAngle=0.02)
    total = alt.Chart(pd.DataFrame({"t": [int(d["count"].sum())]})).mark_text(
        fontSize=24, fontWeight=600, color="#eef4f7", font="Inter").encode(text="t:Q")
    return _dark(alt.layer(arc, total), height)


def zone_bars(frames: pd.DataFrame, alerts: pd.DataFrame, height: int = 200) -> Optional[alt.Chart]:
    if frames.empty:
        return None
    z = frames.groupby("zone")["object_count"].sum().reset_index(name="detections")
    if not alerts.empty:
        z = z.merge(alerts.groupby("zone").size().reset_index(name="alerts"), on="zone", how="left").fillna(0)
    else:
        z["alerts"] = 0
    m = z.melt("zone", ["detections", "alerts"], var_name="metric", value_name="n")
    return _dark(alt.Chart(m).mark_bar(cornerRadiusEnd=3, height={"band": .7}).encode(
        y=alt.Y("zone:N", title=None, sort="-x"), x=alt.X("n:Q", title=None),
        color=alt.Color("metric:N", scale=alt.Scale(domain=["detections", "alerts"], range=["#5b8def", "#ef4444"])),
        yOffset="metric:N", tooltip=["zone", "metric", "n"]), height)


def battery_chart(frames: pd.DataFrame, height: int = 140) -> Optional[alt.Chart]:
    if frames.empty:
        return None
    f = frames.assign(t=pd.to_datetime(frames["ts"]))
    area = alt.Chart(f).mark_area(line={"color": ACCENT}, color=alt.Gradient(
        gradient="linear", stops=[alt.GradientStop(color="#2dd4bf00", offset=0),
                                  alt.GradientStop(color="#2dd4bf55", offset=1)], x1=1, x2=1, y1=1, y2=0)).encode(
        x=alt.X("t:T", title=None, axis=alt.Axis(format="%H:%M")),
        y=alt.Y("battery_pct:Q", title="battery %", scale=alt.Scale(domain=[0, 100])),
        tooltip=[alt.Tooltip("t:T", format="%H:%M"), "battery_pct", "altitude_m"])
    return _dark(area, height)


def objects_json(frame: dict) -> list[dict]:
    try:
        return json.loads(frame.get("objects_json") or "[]")
    except (TypeError, ValueError):  # ValueError covers JSONDecodeError
        return []

"""Offline, dependency-free SVG timelines and a linked event index."""

from __future__ import annotations

import html
import multiprocessing as mp
import os
import sys
from base64 import b64encode
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

COLORS = {
    "train": "#2666be",
    "serve": "#139779",
    "warm": "#9573bd",
    "switch": "#e68627",
    "other": "#667985",
}
MARKS = {
    "switch": "#c05d00",
    "cache_high": "#b77700",
    "cache_full": "#b92f42",
    "utilization": "#3164b5",
    "failure": "#bd293d",
}


def text(value):
    return html.escape(str(value), quote=True)


def describe(event):
    label = event["label"]
    if event["kind"] == "utilization":
        return f"{label} · {event['before']:.0%} → {event['after']:.0%}"
    if event["kind"] in ("cache_high", "cache_full"):
        return f"{label} · {event['ratio']:.1%} ({event['used']:,} / {event['capacity']:,} B)"
    if event["kind"] == "switch":
        extra = f" · step {event['step']}" if "step" in event else ""
        return f"{label} · {event['duration_s']:.4g} s{extra}"
    return label


def scenes(events, radius, end):
    groups = []
    for i, event in enumerate(events):
        t = event["time_s"]
        right = min(end, event.get("end_s", t) + radius)
        if groups and t - events[groups[-1][2][0]]["time_s"] <= radius:
            groups[-1][2].append(i)
            groups[-1][1] = max(right, groups[-1][1])
        else:
            groups.append([max(0, t - radius), right, [i]])
    return groups


def chart(report, start, end, title, events):
    left = 202
    width = 1024
    n = 512
    bottom = 130 + len(report.devices) * 27 + (len(report.links) + len(report.levels) + 1) * 47
    out = []
    add = out.append

    def label(x, y, value, attrs=""):
        add(f'<text x="{x}" y="{y}" {attrs}>{text(value)}</text>')

    def xcoord(t):
        return left + width * (t - start) / (end - start)

    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 {bottom + 48}" width="100%" role="img">'
    )
    add(f'<title>{text(title)}</title><rect width="100%" height="100%" fill="#fff"/>')
    add(
        "<style>text{font:14px system-ui,sans-serif;fill:#243b53;font-variant-numeric:tabular-nums}</style>"
    )
    label(22, 32, title, 'style="font-size:21px;font-weight:650"')
    label(1226, 31, f"{start:.6g} – {end:.6g} s   /   virtual time", 'text-anchor="end"')
    for i, (role, color) in enumerate(COLORS.items()):
        x = left + i * 140
        add(f'<rect x="{x}" y="50" width="12" height="12" rx="2" fill="{color}"/>')
        label(x + 19, 61, role.title())
    label(1226, 61, "Paler = less active", 'text-anchor="end"')
    y = 106
    for i in range(9):
        t = start + (end - start) * i / 8
        x = left + i * width // 8
        add(f'<path d="M{x} 94V{bottom}" stroke="#dce4ed"/>')
        label(x, 86, f"{t:.6g}", 'text-anchor="middle"')

    def caption(name, y):
        short = name if len(name) <= 15 else name[:14] + "…"
        add(f"<g><title>{text(name)}</title>")
        label(22, y, short)
        add("</g>")

    for device in report.devices:
        caption(device, y + 15)
        add(f'<rect x="{left}" y="{y}" width="{width}" height="20" fill="#f1f5f9"/>')
        channels = [
            (r, s.bins(start, end, n)) for (d, r), s in report.activity.items() if d == device
        ]
        first = 0
        prev = None
        for j in range(n + 1):
            state = None
            if j < n and channels:
                role, _bins = max(channels, key=lambda pair: pair[1][j])
                intensity = round(sum(row[j] for _, row in channels) * 10)
                if intensity:
                    state = role, intensity
            if prev != state:
                if prev:
                    color = COLORS[prev[0]]
                    add(
                        f'<rect x="{left + 2 * first}" y="{y}" width="{2 * (j - first)}" height="20" fill="{color}" opacity="{prev[1] / 10}"/>'
                    )
                first = j
                prev = state
        y += 27
    y += 14

    def area(name, values, color):
        nonlocal y
        caption(name, y + 19)
        label(
            190,
            y + 19,
            f"{sum(values) / n:.0%}",
            'text-anchor="end" style="font-weight:600;font-size:12px"',
        )
        pts = " ".join(
            f"{left + 2 * j + 1},{y + 32 - round(v * 32, 1):g}" for j, v in enumerate(values)
        )
        add(
            f'<path d="M{left},{y + 32} L{pts} L{left + width},{y + 32}Z" fill="{color}" opacity=".18"/>'
        )
        add(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.6"/>')
        y += 47

    if report.devices:
        avg = [
            sum(v) / len(report.devices)
            for v in zip(*(s.bins(start, end, n) for s in report.devices.values()))
        ]
        area("GPU busy", avg, "#2666be")
    for name, s in report.links.items():
        area(name, s.bins(start, end, n), "#138471")
    for name, s in report.levels.items():
        area(name, s.bins(start, end, n), "#8858b0")
    for e in events:
        x = xcoord(e["time_s"])
        color = MARKS.get(e["kind"], "#72459c")
        add(
            f'<g><title>{text(describe(e))}</title><line x1="{x:.1f}" x2="{x:.1f}" y1="98" y2="{bottom}" stroke="{color}" stroke-dasharray="3 5" opacity=".6"/><circle cx="{x:.1f}" cy="98" r="3" fill="{color}"/></g>'
        )
    label(
        22,
        bottom + 26,
        "Mean over displayed interval    /    GPU occupancy · link active time · cache fill",
    )
    label(1226, bottom + 26, f"{len(events)} markers", 'text-anchor="end"')
    add("</svg>")
    return "".join(out)


def _render_scene(report, times, task):
    j, left, right = task
    events = report.core[bisect_left(times, left) : bisect_right(times, right)]
    svg = chart(report, left, right, f"Context {j:03}", events)
    (report.directory / f"scene-{j:03}.svg").write_text(svg, encoding="utf-8")


def _init_renderer(report, times):
    # Read-only state inherited once, never serialized with each frame.
    global _scene_report, _scene_times
    _scene_report, _scene_times = report, times


def _render_worker(task):
    _render_scene(_scene_report, _scene_times, task)


def _render_scenes(report, groups, times):
    tasks = [(j, left, right) for j, (left, right, _) in enumerate(groups, 1)]
    workers = 1
    # A live simulation contains generators and cannot be pickled. Only fork
    # from a single-threaded queue child, after the event log has closed.
    if (
        len(tasks) > 1
        and os.getenv("SIM_CPU_COUNT")
        and sys.platform == "linux"
        and not mp.current_process().daemon
        and len(list(Path("/proc/self/task").iterdir())) == 1
    ):
        workers = min(len(tasks), len(os.sched_getaffinity(0)))
    if workers > 1:
        with mp.get_context("fork").Pool(
            workers, initializer=_init_renderer, initargs=(report, times)
        ) as pool:
            pool.map(_render_worker, tasks, chunksize=1)
    else:
        for task in tasks:
            _render_scene(report, times, task)


def render(report, duration):
    folder = report.directory
    events = report.core
    end = duration or 1e-9
    radius = report.context_s or end / 30
    groups = scenes(events, radius, end)

    def image(file):
        return "data:image/svg+xml;base64," + b64encode((folder / file).read_bytes()).decode(
            "ascii"
        )

    (folder / "overview.svg").write_text(
        chart(report, 0, end, "Run fingerprint", events), encoding="utf-8"
    )
    overview = image("overview.svg")
    contexts = []
    times = [e["time_s"] for e in events]
    _render_scenes(report, groups, times)
    rows = []
    for j, (left, right, ids) in enumerate(groups, 1):
        file = f"scene-{j:03}.svg"
        contexts.append(
            f'<template id="view-{j}"><img alt="Event context" src="{image(file)}"></template>'
        )
        for i in ids:
            e = events[i]
            color = MARKS.get(e["kind"], "#72459c")
            zoom = (202 + 1024 * (e["time_s"] - left) / (right - left)) / 12.8
            global_x = (202 + 1024 * e["time_s"] / end) / 12.8
            rows.append(
                f'<a data-view="{j}" data-zoom="{zoom:.4f}" data-global="{global_x:.4f}" href="{file}" data-kind="{text(e["kind"])}" data-reason="{text(e.get("reason", ""))}" style="border-left-color:{color}"><time>{e["time_s"]:.6g} s</time> <b>{text(e["kind"])}</b><span>{text(describe(e))}</span></a>'
            )
    counts = Counter(e["kind"] for e in events)
    stats = "".join(
        f'<button data-kind="{text(k)}">{text(k).replace("_", " ")} <b>{v}</b></button>'
        for k, v in counts.items()
    )
    page = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Simulation · event explorer</title>
<style>
body{max-width:1440px;margin:auto;background:#eef3f8;color:#193452;font:15px system-ui;padding:2vw}
header,section{background:white;border:1px solid #d8e1ea;border-radius:12px;padding:16px;margin-bottom:16px}
h1{font-size:23px;margin:0 0 10px}header div{display:flex;flex-wrap:wrap;gap:8px}button{cursor:pointer;border:0;color:inherit;font:inherit}button.active{background:#193452;color:white}header span,button{background:#eef4fa;padding:6px 10px;border-radius:6px}
img{width:100%;display:block}.plot{display:block;position:relative}.plot:after{content:"";position:absolute;top:12%;bottom:5%;left:var(--pos,-100%);width:2px;background:#e33950;pointer-events:none}main{display:grid;grid-template-columns:minmax(270px,1fr) minmax(0,3fr);gap:16px}
nav{overflow:auto;max-height:560px}nav a{display:block;background:white;padding:10px 12px;border-left:4px solid;margin-bottom:4px;color:inherit;text-decoration:none}
nav a[hidden]{display:none}nav a.active,nav a:hover{background:#dbeafe}time{font-variant-numeric:tabular-nums;margin-right:6px}nav span{display:block;font-size:13px;margin-top:4px;overflow-wrap:anywhere}section{align-self:start}#caption{font-weight:600;overflow-wrap:anywhere}footer a{color:#185588;margin-right:24px}
@media(max-width:900px){main{grid-template-columns:1fr}nav{max-height:230px}}
</style>"""
    page += f'<header><h1>Simulation · {duration:.6g} s virtual</h1><div><span>{report.count:,} log entries</span><button data-kind="" class="active">{len(events)} core events</button>{stats}</div></header>'
    page += f'<section><a id="global" class="plot" href="overview.svg"><img alt="Global timeline" src="{overview}"></a></section>'
    if rows:
        page += (
            "<main><nav>"
            + "".join(rows)
            + '</nav><section><div id="caption">Select a marker</div><a class="plot" id="zoom" href="scene-001.svg"></a></section></main>'
        )
        page += "".join(contexts)
        page += """<script>
const links=document.querySelectorAll("nav a"), zoom=document.querySelector("#zoom");
function select(a){document.querySelector("nav .active")?.classList.remove("active");a.classList.add("active");
zoom.href=a.href;
zoom.replaceChildren(document.getElementById("view-"+a.dataset.view).content.cloneNode(true));
zoom.style.setProperty("--pos",a.dataset.zoom+"%");
document.getElementById("global").style.setProperty("--pos",a.dataset.global+"%");
document.querySelector("#caption").textContent=a.innerText+" "+a.dataset.reason.replaceAll("_"," ")}
links.forEach(a=>a.onclick=e=>{if(e.ctrlKey||e.metaKey)return;e.preventDefault();select(a)});select(links[0]);
for(const button of document.querySelectorAll("button")){
 button.onclick=()=>{
   document.querySelector("button.active")?.classList.remove("active");
   button.classList.add("active");
   for(const a of links) a.hidden=!!button.dataset.kind&&a.dataset.kind!==button.dataset.kind;
   select(document.querySelector("nav a:not([hidden])"));document.querySelector("nav").scrollTop=0;
 };
}
</script>"""
    else:
        page += "<section>No core events crossed the configured thresholds.</section>"
    page += (
        '<footer><a href="core.jsonl">Core events</a><a href="full.jsonl.gz">Full log</a></footer>'
    )
    (folder / "index.html").write_text(page, encoding="utf-8")


def queue_index(output, rows):
    """Link completed reports by job directory. Never include argv or environment."""
    entries = []
    for row in rows:
        directory = row["directory"]
        path = f"{directory}/result/report"
        links = f'<a href="{directory}/run.log">Log</a>'
        if (output / path / "index.html").is_file():
            links = (
                f'<a href="{path}/index.html">Fingerprint</a> · <a href="{path}/core.jsonl">Events</a> · '
                + links
            )
        elapsed = f"{row['seconds']:.2f}s" if "seconds" in row else "—"
        cpus = ",".join(map(str, row.get("cpus", []))) or "—"
        entries.append(
            f"<tr><td>{directory}</td><td>{text(row['name'])}</td><td>{text(row['state'])}</td><td>{cpus}</td><td>{elapsed}</td><td>{links}</td></tr>"
        )
    page = (
        """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Simulation queue</title><style>
body{background:#f1f5f9;color:#193452;font:16px system-ui;margin:5vw auto;padding:12px;max-width:1050px}
table{background:white;width:100%;border-collapse:collapse}th,td{text-align:left;padding:14px;border-bottom:1px solid #dce4ed;overflow-wrap:anywhere}
th{background:#193452;color:white}a{color:#1456aa}section{overflow:auto}
</style><h1>Simulation queue</h1><section><table><thead><tr>
<th>Job</th><th>Workload</th><th>State</th><th>CPUs</th><th>Wall time</th><th>Inspect</th>
</tr></thead><tbody>"""
        + "".join(entries)
        + "</tbody></table></section>"
    )
    tmp = output / "index.html.tmp"
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(output / "index.html")

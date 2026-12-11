"""The simulator as an interactive map in the browser, served on this computer only (127.0.0.1).

    show(Simulator(**abilene()), t=0)   # Ctrl+C stops it
    python -m ntf.simulator.view surf 2024-04-03   # or abilene, switch; the date (UTC) is optional

Abilene is drawn on its real coordinates; networks without coordinates (SURF, SWITCH) by their cables alone.

Time, traffic scale and which links are off are chosen on the page. "Save map" and "Save table" download
white-background SVGs for a paper.
"""
import copy
import math
import webbrowser
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from ntf.simulator.simulator import ABILENE, places


COLUMNS = ("Cable", "Traffic (Gbps)", "Capacity (Gbps)", "Loss (Gbps)", "On/off")
GBPS = 1e9  # bit/s
MAX_SCALE = 100
BLUE_BELOW, RED_ABOVE = 70, 100
ORANGE, RED, GREY = "#E69F00", "#D55E00", "#64748b"
SCREEN = {"blue": "#56B4E9", "bg": "#0b1120", "glow": "#16213a", "land": "#1c2740", "coast": "#2c3a57",
          "text": "#e2e8f0", "muted": "#94a3b8"}
PAPER = {"blue": "#0072B2", "bg": "#ffffff", "glow": "#ffffff", "land": "#eeeeee", "coast": "#999999",
         "text": "#000000", "muted": "#444444"}
MIN_WIDTH, EXTRA_WIDTH = 1.5, 7.5
NODE_RADIUS = 5
PX_PER_DEGREE, WEST, EAST, NORTH, SOUTH, TOP, LEGEND = 18, -128, -66, 50.5, 24, 90, 56
X_STRETCH = math.cos(math.radians(38))
SHIFT = {"ATLA-M5": (-2.2, 0.3)}  # same coordinates as ATLAng; pull it apart so the link between them shows
LABEL_AT = {"SNVAng": (6, 18, "end"), "LOSAng": (6, 18, "end"), "KSCYng": (-4, 18, "end"),
            "DNVRng": (4, -10, "start"), "CHINng": (0, -10, "middle")}
WIDTH = round((EAST - WEST) * PX_PER_DEGREE * X_STRETCH)
HEIGHT = round(TOP + (NORTH - SOUTH) * PX_PER_DEGREE + LEGEND)


def show(sim, t=0, sleeping=(), one_way=False, port=0, title=None):
    """Serve the map of step t of `sim` on this computer only and open it in the browser.

    sleeping, one_way: what is asleep at the start, as for sim.step(). On the map each one-way link is switched
    on its own. The page starts at sim.scale and can change it. title: the network's name on the page
    (default Abilene or Network). Ctrl+C stops it.
    """
    where = layout(sim)
    title = title or ("Abilene" if where["outline"] else "Network")
    start_off = [k for k, on in enumerate(sim.loads(sleeping, t, one_way)["on"]) if not on]
    # full thickness = the busiest link of the whole data with all links on, at the page's traffic scale: the same
    # for every step and every scale, so lines compare over time and never blow up with heavier traffic
    top = _scaled(sim, 1).loads((), slice(None))["load"].max() / GBPS
    steps = len(sim.od)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path not in ("/", "/map.svg", "/table.svg"):
                return self.send_error(404)
            query = parse_qs(url.query, keep_blank_values=True)
            try:
                off = parse_off(query["off"][0], len(sim.links)) if "off" in query else start_off
                step = parse_step(query["t"][0], steps) if "t" in query else t
                scale = parse_scale(query["scale"][0]) if "scale" in query else sim.scale
            except ValueError as e:
                return self.send_error(400, str(e))
            s = _scaled(sim, scale)
            result = s.loads(off, step, one_way=True)
            result["cables"] = cable_list(s, result)
            before = (s.loads((), step)["load"] / GBPS).tolist()
            if url.path == "/":
                svg = render(result, before, top * scale, step, scale, where)
                body, kind = page(svg, result, step, steps, scale, title, where["width"]), "text/html; charset=utf-8"
            elif url.path == "/map.svg":
                body, kind = render(result, before, top * scale, step, scale, where, paper=True), "image/svg+xml"
            else:
                body, kind = table_svg(result), "image/svg+xml"
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_port}{_url(t, start_off, sim.scale)}"
    print(f"Map at {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def layout(sim):
    """Where each router goes on the map, and the map's size. Abilene: its real coordinates, over a US outline.
    Networks without coordinates: a Kamada-Kawai drawing (screen distance follows the number of hops between
    routers), the same every time."""
    where = places() if (ABILENE / "topo-2003-04-10.txt").is_file() else {}
    if set(sim.names) <= set(where):
        xy = {name: _xy(lat + SHIFT.get(name, (0, 0))[0], lon + SHIFT.get(name, (0, 0))[1])
              for name, (_, lat, lon) in where.items() if name in sim.names}
        labels = {name: (where[name][0] + (" (M5)" if name == "ATLA-M5" else ""), *LABEL_AT.get(name, (8, 4, "start")))
                  for name in xy}
        outline = "M" + " L".join("%.1f %.1f" % _xy(lat, lon) for lon, lat in US_OUTLINE) + "Z"
        return {"xy": xy, "labels": labels, "outline": outline, "width": WIDTH, "height": HEIGHT}
    import networkx as nx
    graph = nx.Graph()
    graph.add_nodes_from(range(sim.n))
    graph.add_edges_from(sim.links.tolist())
    pos = nx.kamada_kawai_layout(graph)
    width = max(WIDTH, round(60 * math.sqrt(sim.n)))  # about the same room per router as Abilene's map
    (left, low), (right, high) = [[f(p[i] for p in pos.values()) for i in (0, 1)] for f in (min, max)]
    zoom = (width - 80) / ((right - left) or 1)
    height = TOP + round(zoom * (high - low)) + 30 + LEGEND  # as tall as the drawing needs
    xy = {sim.names[i]: (40 + zoom * (x - left), TOP + 10 + zoom * (high - y)) for i, (x, y) in pos.items()}
    return {"xy": xy, "labels": {}, "outline": None, "width": width, "height": height}


def cable_list(sim, result):
    """One step's result from sim.loads() or sim.step() as the cable list: a row per one-way link, in Gbps."""
    return [dict(zip(COLUMNS, (f"{sim.names[a]},{sim.names[b]}", load / GBPS, capacity / GBPS, loss / GBPS,
                               "on" if on else "off")))
            for (a, b), load, capacity, loss, on in zip(sim.links.tolist(), result["load"].tolist(),
                                                        sim.capacity.tolist(), result["loss"].tolist(),
                                                        result["on"].tolist())]


def parse_off(text, count):
    """'3,16' (one-way link ids, 0 to count - 1) -> [3, 16]."""
    try:
        off = sorted({int(k) for k in text.split(",") if k})
    except ValueError:
        raise ValueError("off must be link ids separated by commas") from None
    if not all(0 <= k < count for k in off):
        raise ValueError(f"off must be one-way link ids 0-{count - 1}")
    return off


def parse_step(text, steps):
    """'123' -> 123, a step from 0 to steps - 1."""
    try:
        t = int(text)
    except ValueError:
        raise ValueError("t must be a whole number") from None
    if not 0 <= t < steps:
        raise ValueError(f"t must be a step from 0 to {steps - 1}")
    return t


def parse_scale(text):
    """'1.5' -> 1.5, a traffic scale from 0 to MAX_SCALE."""
    try:
        scale = float(text)
    except ValueError:
        raise ValueError("scale must be a number") from None
    if not 0 <= scale <= MAX_SCALE:  # also refuses nan
        raise ValueError(f"scale must be from 0 to {MAX_SCALE}")
    return scale


def render(result, before, top, t, scale, where, paper=False):
    """The map of step t at traffic scale `scale` as SVG, from a result with its cable list.

    before: Gbps per link with all links on. top: the Gbps of a full-thickness line. where: from layout().
    paper=True: white background, no shadow and no click links, for a figure in a paper.
    """
    th = PAPER if paper else SCREEN
    xy, width, height = where["xy"], where["width"], where["height"]
    widest = top or 1
    off = {k for k, c in enumerate(result["cables"]) if c["On/off"] == "off"}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'font-family="system-ui, -apple-system, Helvetica, Arial, sans-serif" font-size="13" fill="{th["text"]}">',
           '<defs><radialGradient id="bg" cx="50%" cy="45%" r="75%">'
           f'<stop offset="0" stop-color="{th["glow"]}"/><stop offset="1" stop-color="{th["bg"]}"/></radialGradient>'
           '<filter id="lift"><feDropShadow dx="0" dy="6" stdDeviation="8" flood-opacity="0.55"/></filter>'
           '<style>a { cursor: pointer } a:hover { filter: brightness(1.4) }</style></defs>',
           f'<rect width="{width}" height="{height}" fill="url(#bg)"/>']
    if where["outline"]:
        out.append(f'<path d="{where["outline"]}" fill="{th["land"]}" stroke="{th["coast"]}" stroke-linejoin="round"'
                   + ('/>' if paper else ' filter="url(#lift)"/>'))
    lanes = {}  # parallel links between the same two routers sit side by side
    for k, cable in enumerate(result["cables"]):
        a, b = cable["Cable"].split(",")
        lane = lanes[a, b] = lanes.get((a, b), -1) + 1
        href = None if paper else _url(t, off ^ {k}, scale)
        out.append(_link(k, xy[a], xy[b], cable, before[k], widest, href, _colour(cable, th["blue"]), lane))
    for name, (x, y) in xy.items():
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{NODE_RADIUS}" fill="{th["text"]}" stroke="{th["bg"]}" '
                   f'stroke-width="2"><title>{escape(name)}</title></circle>')
        if name in where["labels"]:
            label, dx, dy, anchor = where["labels"][name]
            out.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" '
                       f'stroke="{th["bg"]}" stroke-width="3" stroke-linejoin="round" paint-order="stroke">'
                       f'{escape(label)}</text>')
    lost = RED if result["lost_pct"] > 0 else th["text"]
    out += [f'<text x="20" y="32" font-size="15" fill="{th["muted"]}">Links off '
            f'<tspan font-size="20" font-weight="600" fill="{th["text"]}">{result["links_off"]} / {len(result["cables"])}</tspan></text>',
            f'<text x="20" y="60" font-size="15" fill="{th["muted"]}">Traffic lost '
            f'<tspan font-size="20" font-weight="600" fill="{lost}">{result["lost_pct"]:.1f}%</tspan></text>']
    if result["broken"]:
        out.append(f'<text x="20" y="86" font-size="15" font-weight="bold" fill="{RED}">'
                   f'⚠ NETWORK BROKEN: split into {escape(result["groups_text"])}</text>')
    out += _legend(th, height)
    out.append("</svg>")
    return "\n".join(out)


def table_svg(result):
    """The cable list as an SVG table in the usual paper style: white, black text, three horizontal rules."""
    column, pad, line = 130, 16, 20
    right = [pad + column * (j + 1) for j in range(len(COLUMNS))]
    rows = [[escape(c) for c in COLUMNS]] + [[_fmt(v) for v in c.values()] for c in result["cables"]]
    mid = pad + line + 2
    bottom = mid + line * (len(rows) - 1) + 4
    width, height = right[-1] + pad, bottom + pad
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           'font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#000">',
           f'<rect width="{width}" height="{height}" fill="#fff"/>']
    out += [f'<line x1="{pad}" y1="{y}" x2="{right[-1]}" y2="{y}" stroke="#000" stroke-width="{w}"/>'
            for y, w in ((pad, 1.5), (mid, 0.75), (bottom, 1.5))]
    for r, cells in enumerate(rows):
        y = pad + 15 if r == 0 else mid + line * r - 5
        out += [f'<text x="{pad}" y="{y}">{cells[0]}</text>']
        out += [f'<text x="{right[j]}" y="{y}" text-anchor="end">{v}</text>' for j, v in enumerate(cells) if j]
    out.append("</svg>")
    return "\n".join(out)


SCRIPT = """
// Swap in the new map, table and save links instead of reloading the page: faster, and the scroll stays put.
const form = document.querySelector(".controls"), t = form.elements.t;
let latest = 0;
async function update() {
  if (!form.reportValidity()) return;
  document.getElementById("shown").value = t.value;
  form.querySelector("[data-step='-1']").disabled = t.value === t.min;
  form.querySelector("[data-step='1']").disabled = t.value === t.max;
  form.querySelector("[data-all-on]").disabled = !form.elements.off.value;
  const query = "/?" + new URLSearchParams(new FormData(form)), ticket = ++latest;
  const response = await fetch(query);
  if (!response.ok) return;
  const doc = new DOMParser().parseFromString(await response.text(), "text/html");
  if (ticket !== latest) return;  // a newer change is already on its way
  for (const id of ["save", "live"]) document.getElementById(id).replaceWith(doc.getElementById(id));
  history.replaceState(null, "", query);
}
form.addEventListener("input", update);
form.addEventListener("submit", event => { event.preventDefault(); update(); });
form.addEventListener("click", event => {
  const step = event.target.dataset.step;
  if (step) { t.value = Number(t.value) + Number(step); update(); }
  if ("allOn" in event.target.dataset) { form.elements.off.value = ""; update(); }
});
document.addEventListener("click", event => {
  const link = event.target.closest("#live a");
  if (!link) return;
  event.preventDefault();
  form.elements.off.value = new URL(link.getAttribute("href"), location.href).searchParams.get("off");
  update();
});
"""


def page(svg, result, t, steps, scale, title, width):
    """The HTML page for step t of steps at traffic scale `scale`: the controls, the map (`width` px), then the
    cable list."""
    header = ('<th class="name">Source</th><th></th><th class="name">Destination</th>'
              + "".join(f"<th>{escape(c)}</th>" for c in COLUMNS[1:]))
    rows = "".join(f'<tr class="{c["On/off"]}">'
                   + '<td class="name">{}</td><td class="arrow">→</td><td class="name">{}</td>'.format(
                       *map(escape, c["Cable"].split(",")))
                   + "".join(f"<td>{_fmt(v)}</td>" for v in list(c.values())[1:]) + "</tr>"
                   for c in result["cables"])
    off = _off_param(k for k, c in enumerate(result["cables"]) if c["On/off"] == "off")
    slug = escape(title.split()[0].lower())
    return f"""<!DOCTYPE html>
<html lang="en"><meta charset="utf-8"><title>{escape(title)} simulator</title>
<style>
body {{ font-family: system-ui, -apple-system, Helvetica, Arial, sans-serif; margin: 24px auto; padding: 0 16px;
        max-width: {max(width, 1000)}px; background: {SCREEN["bg"]}; color: {SCREEN["text"]}; }}
header {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; }}
h1 {{ font-size: 22px; font-weight: 600; margin: 0 0 4px; }}
p {{ color: {SCREEN["muted"]}; }}
.save {{ color: {SCREEN["text"]}; text-decoration: none; padding: 6px 12px; margin-left: 8px; border-radius: 8px;
         border: 1px solid #334155; background: #16213a; white-space: nowrap; }}
.save:hover {{ border-color: {SCREEN["blue"]}; }}
svg {{ width: 100%; height: auto; border-radius: 14px; border: 1px solid #1e293b; box-shadow: 0 10px 30px #0008; }}
table {{ border-collapse: collapse; margin-top: 24px; width: 100%; font-variant-numeric: tabular-nums; }}
caption {{ text-align: left; font-weight: 600; padding-bottom: 8px; }}
th, td {{ padding: 6px 12px; text-align: right; }} .name {{ text-align: left; }}
.arrow {{ text-align: center; padding: 6px 0; color: {SCREEN["muted"]}; }}
td:last-child {{ text-transform: uppercase; }}
th {{ color: {SCREEN["muted"]}; font-weight: 600; border-bottom: 1px solid #1e293b; }}
td {{ border-top: 1px solid {SCREEN["bg"]}; }}
/* On/off only, not load: green is not used on the map, grey is the map's own "off" colour */
tr.on td {{ background: rgba(0, 158, 115, 0.16); }}
tr.off td {{ color: {GREY}; }}
.controls {{ display: grid; grid-template-columns: auto 1fr; gap: 12px 20px; align-items: center; margin: 0 0 16px;
             padding: 14px 18px; border: 1px solid #1e293b; border-radius: 14px; background: {SCREEN["glow"]}; }}
.controls label {{ color: {SCREEN["muted"]}; font-weight: 600; }}
.row {{ display: flex; align-items: center; gap: 12px; }}
.row .save {{ margin-left: 0; }}
.row input[type=range] {{ flex: 1; accent-color: {SCREEN["blue"]}; }}
.row input[type=number] {{ width: 5em; padding: 6px 8px; border-radius: 8px; border: 1px solid #334155; font: inherit;
                          background: {SCREEN["bg"]}; color: {SCREEN["text"]}; }}
.row span {{ color: {SCREEN["muted"]}; white-space: nowrap; font-variant-numeric: tabular-nums; }}
button.save {{ font: inherit; cursor: pointer; }}
.save:disabled {{ opacity: 0.4; cursor: default; border-color: #334155; }}
</style>
<header><h1>{escape(title)} simulator</h1>
<nav id="save"><a class="save" href="/map.svg?t={t}&amp;off={off}&amp;scale={scale:g}" download="{slug}-map.svg">Save map</a>
<a class="save" href="/table.svg?t={t}&amp;off={off}&amp;scale={scale:g}" download="{slug}-cables.svg">Save table</a></nav></header>
<p>Click a line to switch that link (that direction only) on or off. Hover a line for details.
The saved map and table are white-background SVGs, ready for a paper.</p>
<form class="controls" action="/">
<label for="t">Time</label>
<div class="row"><button type="button" class="save" data-step="-1"{" disabled" if t == 0 else ""}>◀ 5 min</button>
<input id="t" type="range" name="t" min="0" max="{steps - 1}" value="{t}">
<button type="button" class="save" data-step="1"{" disabled" if t == steps - 1 else ""}>5 min ▶</button>
<span>Step <output id="shown">{t}</output> / {steps - 1} · 5 min each</span></div>
<label for="scale">Traffic scale</label>
<div class="row"><input id="scale" type="number" name="scale" min="0" max="{MAX_SCALE}" step="any" value="{scale:g}">
<span>× the traffic in the data</span></div>
<label>Links</label>
<div class="row"><button type="button" class="save" data-all-on{" disabled" if not off else ""}>Turn all links back on</button></div>
<input type="hidden" name="off" value="{off}"></form>
<div id="live">{svg}
<table><caption>Cable list</caption><tr>{header}</tr>{rows}</table></div>
<script>{SCRIPT}</script>
</html>"""


def _xy(lat, lon):
    return (lon - WEST) * PX_PER_DEGREE * X_STRETCH, TOP + (NORTH - lat) * PX_PER_DEGREE


def _off_param(off):
    return ",".join(str(k) for k in sorted(off))


def _url(t, off, scale):
    return f"/?t={t}&off={_off_param(off)}&scale={scale:g}"


def _scaled(sim, scale):
    """The same simulator with every demand multiplied by `scale`; shares the data and saved routes, sim unchanged."""
    s = copy.copy(sim)
    s.scale = scale
    return s


def _fmt(value):
    return f"{value:.2f}" if isinstance(value, float) else escape(value)


def _colour(cable, blue):
    if cable["On/off"] == "off":
        return GREY
    pct = 100 * cable["Traffic (Gbps)"] / cable["Capacity (Gbps)"]
    return blue if pct < BLUE_BELOW else ORANGE if pct <= RED_ABOVE else RED


def _link(k, start, end, cable, before, scale, href, colour, lane=0):
    """One one-way link: a line on the right-hand side of travel with a half-arrow, its tooltip and click target.
    lane: how many parallel links in the same direction lie between it and the centre line."""
    traffic, capacity, state = cable["Traffic (Gbps)"], cable["Capacity (Gbps)"], cable["On/off"]
    width = MIN_WIDTH + EXTRA_WIDTH * min(traffic / scale, 1)  # rerouted traffic above `scale` gets the thickest line
    (x1, y1), (x2, y2) = start, end
    length = math.hypot(x2 - x1, y2 - y1) or 1
    ux, uy = (x2 - x1) / length, (y2 - y1) / length

    def at(along, right):
        return f"{x1 + ux * along - uy * right:.1f},{y1 + uy * along + ux * right:.1f}"

    a, b, mid, s = NODE_RADIUS + 2, length - NODE_RADIUS - 2, length / 2, 5 + width / 2
    side = lane * (2 + MIN_WIDTH + EXTRA_WIDTH)
    centre, outer = side + 1.5 + width / 2, side + 1.5 + width + 5
    hit = 6.5 + width
    dash = ' stroke-dasharray="5 4"' if state == "off" else ""
    tip = (f"{cable['Cable'].replace(',', ' → ')} (one-way link {k})\n"
           f"Capacity: {capacity:.2f} Gbps\n"
           f"Traffic before the cuts: {before:.2f} Gbps\n"
           f"Traffic with the cuts: {traffic:.2f} Gbps\n"
           f"Full: {100 * traffic / capacity:.1f}%\n"
           f"{state.capitalize()} (click to switch {'off' if state == 'on' else 'on'})")
    return (f'<a{f' href="{escape(href)}"' if href else ""}><title>{escape(tip)}</title>'
            f'<polyline points="{at(a, side + hit / 2)} {at(b, side + hit / 2)}" stroke="transparent" stroke-width="{hit:.1f}"/>'
            f'<polyline points="{at(a, centre)} {at(b, centre)}" stroke="{colour}" '
            f'stroke-width="{width:.1f}" stroke-linecap="round"{dash} fill="none"/>'
            f'<polygon points="{at(mid + s, 1.5)} {at(mid - s, 1.5)} {at(mid - s, outer)}" fill="{colour}"/></a>')


def _legend(th, height):
    y = height - LEGEND + 16
    items = [(16, th["blue"], "", f"under {BLUE_BELOW}% full"), (166, ORANGE, "", f"{BLUE_BELOW}–{RED_ABOVE}% full"),
             (306, RED, "", f"over {RED_ABOVE}% full (traffic lost)"), (546, GREY, ' stroke-dasharray="5 4"', "off")]
    out = [f'<line x1="{x}" y1="{y}" x2="{x + 28}" y2="{y}" stroke="{c}" stroke-width="4" stroke-linecap="{'butt' if d else 'round'}"{d}/>'
           f'<text x="{x + 36}" y="{y + 4}">{t}</text>' for x, c, d, t in items]
    out.append(f'<text x="16" y="{y + 26}" fill="{th["muted"]}">Thicker = more traffic. Each line runs on the right-hand side of '
               f'its direction; the half-arrow points the way.</text>')
    return out


# Outline of the contiguous United States (lon, lat), simplified from Natural Earth (public domain).
US_OUTLINE = [
    (-122.84, 49), (-120, 49), (-117.03, 49), (-116.05, 49), (-113, 49), (-110.05, 49),
    (-107.05, 49), (-104.05, 49.0), (-100.65, 49), (-97.23, 49.0), (-95.16, 49), (-95.16,
    49.38), (-94.82, 49.39), (-94.64, 48.84), (-94.33, 48.67), (-93.63, 48.61), (-92.61, 48.45),
    (-91.64, 48.14), (-90.83, 48.27), (-89.6, 48.01), (-89.27, 48.02), (-88.38, 48.3), (-87.44,
    47.94), (-86.46, 47.55), (-85.65, 47.22), (-84.88, 46.9), (-84.78, 46.64), (-84.54, 46.54),
    (-84.6, 46.44), (-84.34, 46.41), (-84.14, 46.51), (-84.09, 46.28), (-83.89, 46.12), (-83.62,
    46.12), (-83.47, 45.99), (-83.59, 45.82), (-82.55, 45.35), (-82.34, 44.44), (-82.14, 43.57),
    (-82.43, 42.98), (-82.9, 42.43), (-83.12, 42.08), (-83.14, 41.98), (-83.03, 41.83), (-82.69,
    41.68), (-82.44, 41.68), (-81.28, 42.21), (-80.25, 42.37), (-78.94, 42.86), (-78.92, 42.97),
    (-79.01, 43.27), (-79.17, 43.47), (-78.72, 43.63), (-77.74, 43.63), (-76.82, 43.63), (-76.5,
    44.02), (-76.38, 44.1), (-75.32, 44.82), (-74.87, 45.0), (-73.35, 45.01), (-71.51, 45.01),
    (-71.41, 45.26), (-71.08, 45.31), (-70.66, 45.46), (-70.31, 45.91), (-70.0, 46.69), (-69.24,
    47.45), (-68.91, 47.19), (-68.23, 47.35), (-67.79, 47.07), (-67.79, 45.7), (-67.14, 45.14),
    (-66.96, 44.81), (-68.03, 44.33), (-69.06, 43.98), (-70.12, 43.68), (-70.65, 43.09),
    (-70.81, 42.87), (-70.83, 42.34), (-70.5, 41.8), (-70.08, 41.78), (-70.19, 42.15), (-69.88,
    41.92), (-69.97, 41.64), (-70.64, 41.48), (-71.12, 41.49), (-71.86, 41.32), (-72.3, 41.27),
    (-72.88, 41.22), (-73.71, 40.93), (-72.24, 41.12), (-71.94, 40.93), (-73.34, 40.63),
    (-73.98, 40.63), (-73.95, 40.75), (-74.26, 40.47), (-73.96, 40.43), (-74.18, 39.71),
    (-74.91, 38.94), (-74.98, 39.2), (-75.2, 39.25), (-75.53, 39.5), (-75.32, 38.96), (-75.07,
    38.78), (-75.06, 38.4), (-75.38, 38.02), (-75.94, 37.22), (-76.03, 37.26), (-75.72, 37.94),
    (-76.23, 38.32), (-76.35, 39.15), (-76.54, 38.72), (-76.33, 38.08), (-76.99, 38.24), (-76.3,
    37.92), (-76.26, 36.97), (-75.97, 36.9), (-75.87, 36.55), (-75.73, 35.55), (-76.36, 34.81),
    (-77.4, 34.51), (-78.05, 33.93), (-78.55, 33.86), (-79.06, 33.49), (-79.2, 33.16), (-80.3,
    32.51), (-80.86, 32.03), (-81.34, 31.44), (-81.49, 30.73), (-81.31, 30.04), (-80.98, 29.18),
    (-80.54, 28.47), (-80.53, 28.04), (-80.06, 26.88), (-80.09, 26.21), (-80.13, 25.82),
    (-80.38, 25.21), (-80.68, 25.08), (-81.17, 25.2), (-81.33, 25.64), (-81.71, 25.87), (-82.24,
    26.73), (-82.71, 27.5), (-82.86, 27.89), (-82.65, 28.55), (-82.93, 29.1), (-83.71, 29.94),
    (-84.1, 30.09), (-85.11, 29.64), (-85.29, 29.69), (-85.77, 30.15), (-86.4, 30.4), (-87.53,
    30.27), (-88.42, 30.38), (-89.18, 30.32), (-89.59, 30.16), (-89.41, 29.89), (-89.43, 29.49),
    (-89.22, 29.29), (-89.41, 29.16), (-89.78, 29.31), (-90.15, 29.12), (-90.88, 29.15),
    (-91.63, 29.68), (-92.5, 29.55), (-93.23, 29.78), (-93.85, 29.71), (-94.69, 29.48), (-95.6,
    28.74), (-96.59, 28.31), (-97.14, 27.83), (-97.37, 27.38), (-97.38, 26.69), (-97.33, 26.21),
    (-97.14, 25.87), (-97.53, 25.84), (-98.24, 26.06), (-99.02, 26.37), (-99.3, 26.84), (-99.52,
    27.54), (-100.11, 28.11), (-100.46, 28.7), (-100.96, 29.38), (-101.66, 29.78), (-102.48,
    29.76), (-103.11, 28.97), (-103.94, 29.27), (-104.46, 29.57), (-104.71, 30.12), (-105.04,
    30.64), (-105.63, 31.08), (-106.14, 31.4), (-106.51, 31.75), (-108.24, 31.75), (-108.24,
    31.34), (-109.03, 31.34), (-111.02, 31.33), (-113.3, 32.04), (-114.81, 32.53), (-114.72,
    32.72), (-115.99, 32.61), (-117.13, 32.54), (-117.3, 33.05), (-117.94, 33.62), (-118.41,
    33.74), (-118.52, 34.03), (-119.08, 34.08), (-119.44, 34.35), (-120.37, 34.45), (-120.62,
    34.61), (-120.74, 35.16), (-121.71, 36.16), (-122.55, 37.55), (-122.51, 37.78), (-122.95,
    38.11), (-123.73, 38.95), (-123.87, 39.77), (-124.4, 40.31), (-124.18, 41.14), (-124.21,
    42.0), (-124.53, 42.77), (-124.14, 43.71), (-124.02, 44.62), (-123.9, 45.52), (-124.08,
    46.86), (-124.4, 47.72), (-124.69, 48.18), (-124.57, 48.38), (-123.12, 48.04), (-122.59,
    47.1), (-122.34, 47.36), (-122.5, 48.18), (-122.84, 49),
]


if __name__ == "__main__":
    import sys
    from ntf.simulator.simulator import ISP, Simulator, abilene, isp
    name, *start = sys.argv[1:] or ["abilene"]
    print(f"Loading {name.upper()} from this computer (SURF takes about 10 s) ...", flush=True)
    if name.lower() == "abilene":
        show(Simulator(**abilene()))
    else:
        show(Simulator(**isp(ISP / name.upper(), *start)), title=f"{name.upper()} (stand-in demand)")

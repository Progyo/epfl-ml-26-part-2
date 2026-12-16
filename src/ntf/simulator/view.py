"""The simulator as an interactive map in the browser, served on this computer only (127.0.0.1).

    show(Simulator(**abilene()), t=0)   # Ctrl+C stops it
    python -m ntf.simulator.view surf 2024-04-03   # or abilene, switch; the date (UTC) is optional
    python -m ntf.simulator.view switch --agent hypnos --agent experiments/rl_runs/switch-sweep/0304-main-x2-d10-15-all-s0

Abilene is drawn on its real coordinates; networks without coordinates (SURF, SWITCH) by their cables alone.

Time, traffic scale and which links are off are chosen on the page. "Save map" and "Save table" download
white-background SVGs for a paper.

Controllers: any sleep controller (Hypnos, all on, an RL policy from ntf.rl.train, or any SleepModel through
show(..., agents=...)) can run the network instead of clicks. Its panel shows the links it has put to sleep at each
step, with a halo around the links that switched at that step, and Play moves time on by itself. A second panel shows
another controller, or manual clicks, side by side at the same step. The runs are played as ntf.evaluation.rollout
plays them (same simulator, delays and connectivity repair); see ntf.evaluation.replay. With --agent the network is
the one the controllers are trained on (Abilene from the tszoo h5; SWITCH and SURF with their tomogravity traffic
matrix from main.py), not the data above; scale and delays default to the first RL run's own.
"""
import copy
import json
import math
import threading
import traceback
import webbrowser
from dataclasses import dataclass, replace
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

import numpy as np

from ntf.simulator import fast
from ntf.simulator.simulator import ABILENE, places


COLUMNS = ("Cable", "Traffic (Gbps)", "Capacity (Gbps)", "Loss (Gbps)", "On/off")
GBPS = 1e9  # bit/s
MAX_SCALE = 100
MAX_DELAY = 1440  # minutes
STEP_MINUTES = 5
MANUAL = "manual"  # a panel switched by clicks, not by a controller
BLUE_BELOW, RED_ABOVE = 70, 100
ORANGE, RED, GREY = "#E69F00", "#D55E00", "#64748b"
SCREEN = {"blue": "#56B4E9", "bg": "#0b1120", "glow": "#16213a", "land": "#1c2740", "coast": "#2c3a57",
          "text": "#e2e8f0", "muted": "#94a3b8", "halo": "#F0E442"}
PAPER = {"blue": "#0072B2", "bg": "#ffffff", "glow": "#ffffff", "land": "#eeeeee", "coast": "#999999",
         "text": "#000000", "muted": "#444444", "halo": "#CC79A7"}
MIN_WIDTH, EXTRA_WIDTH = 1.5, 7.5
NODE_RADIUS = 5
PX_PER_DEGREE, WEST, EAST, NORTH, SOUTH, TOP, LEGEND = 18, -128, -66, 50.5, 24, 90, 56
X_STRETCH = math.cos(math.radians(38))
SHIFT = {"ATLA-M5": (-2.2, 0.3)}  # same coordinates as ATLAng; pull it apart so the link between them shows
LABEL_AT = {"SNVAng": (6, 18, "end"), "LOSAng": (6, 18, "end"), "KSCYng": (-4, 18, "end"),
            "DNVRng": (4, -10, "start"), "CHINng": (0, -10, "middle")}
WIDTH = round((EAST - WEST) * PX_PER_DEGREE * X_STRETCH)
HEIGHT = round(TOP + (NORTH - SOUTH) * PX_PER_DEGREE + LEGEND)


@dataclass(frozen=True)
class State:
    """What the page shows: step t at traffic scale `scale`; what runs each panel (left, right): MANUAL, a
    controller's name, or "" for no right panel; the one-way links switched off by hand in each manual panel; and
    the delays of the controllers' runs, in minutes (sleep: a cable asked to sleep still carries traffic that long;
    wake: one asked to wake carries none that long)."""
    t: int
    scale: float
    left: str
    right: str = ""
    off: tuple = ()
    off_right: tuple = ()
    sleep: float = 0.0
    wake: float = 0.0

    def query(self, **changes):
        """The page's URL for this state, with `changes` (fields of State)."""
        s = replace(self, **changes)
        return "/?" + urlencode({"t": s.t, "scale": f"{s.scale:g}", "left": s.left, "right": s.right,
                                 "off": _off_param(s.off), "off_right": _off_param(s.off_right),
                                 "sleep": f"{s.sleep:g}", "wake": f"{s.wake:g}"}, safe=",")

    def panels(self):
        """(side, what runs it, its hand-picked off links) for each panel shown."""
        return [(side, name, off) for side, name, off in (("left", self.left, self.off),
                                                          ("right", self.right, self.off_right)) if name]


def show(sim, t=0, sleeping=(), one_way=False, port=0, title=None, data=None, agents=None, first=0, splits=None):
    """Serve the map of step t of `sim` on this computer only and open it in the browser.

    sleeping, one_way: what is asleep at the start in the manual panel, as for sim.step(). On the map each one-way
    link is switched on its own. The page starts at sim.scale and can change it. title: the network's name on the page
    (default Abilene or Network). Ctrl+C stops it.

    agents: name -> function (sim, data) -> a fresh SleepModel (ntf.evaluation.replay.Agent): controllers the page
    can let run the network, in place of clicks. The page opens with the first in a single panel; a second panel
    side by side is chosen on the page. They need data: the NetworkData whose demand sim replays (sim.od, before sim.scale), as
    ntf.rl.environment.build makes them; its link loads also set the thickest line. first: the first step the
    controllers can decide at (where the forecasts of every one of them start); before it their panels show every
    link on. The page starts with sim's delays (sleep_steps, wake_steps) and can change them.
    splits: (name, {'train': (first, end), 'val': ..., 'test': ...}) of RL runs (ntf.evaluation.replay.split), for
    an overlay on the traffic chart: the first, and a note when the others differ.
    """
    agents = dict(agents or {})
    if agents and data is None:
        raise ValueError("controllers need `data`, the NetworkData whose demand sim replays")
    if MANUAL in agents or "" in agents:
        raise ValueError(f"the names {MANUAL!r} and '' are taken: name the controllers otherwise")
    where = layout(sim)
    title = title or ("Abilene" if where["outline"] else "Network")
    slug = title.split()[0].lower()
    start_off = tuple(k for k, on in enumerate(sim.loads(sleeping, t, one_way)["on"]) if not on)
    # full thickness = the busiest link of the whole data with all links on, at the page's traffic scale: the same
    # for every step and every scale, so lines compare over time and never blow up with heavier traffic
    if data is None:
        top = _scaled(sim, 1).loads((), slice(None))["load"].max() / GBPS
        times = None
    else:  # its loads, in Gbit/s: routing all of sim.od at once would read the whole matrix (GBs for SWITCH)
        top = float(np.nanmax(data.loads.to_numpy()))
        times = list(data.loads.index.strftime("%Y-%m-%d %H:%M UTC"))
    steps = len(sim.od)
    print("Working out the traffic over time ...", flush=True)
    series, index = traffic(sim), (data.loads.index if data is not None else None)
    charts = {}  # traffic scale -> the chart's HTML
    names = list(agents)
    start = State(t, sim.scale, names[0] if names else MANUAL, "", start_off,
                  sleep=STEP_MINUTES * sim.sleep_steps, wake=STEP_MINUTES * sim.wake_steps)
    if agents:
        from ntf.evaluation.replay import Replay
        from ntf.rl.environment import cable_names
        cable_of = {k: name for name, links in zip(cable_names(sim), sim.cables) for k in links}
    # The simulator and the controllers' runs at one traffic scale and one pair of delays, the last asked for;
    # requests take turns, since the runs and the simulator's saved routings change as they are used.
    world, lock = {}, threading.Lock()

    def at(state):
        key = (state.scale, state.sleep, state.wake)
        if world.get("key") != key:
            s = _scaled(sim, state.scale)
            # as Simulator.__init__ rounds them: shut-offs down, wake-ups up, to whole steps
            s.sleep_steps, s.wake_steps = math.floor(state.sleep / STEP_MINUTES), math.ceil(state.wake / STEP_MINUTES)
            world.clear()
            world.update(key=key, sim=s, replay=Replay(data, s, agents, first=first) if agents else None)
        return world["sim"], world["replay"]

    def panels(state):
        """Each panel of `state`: its side, name, result (with the cable list) and the loads with every link on;
        for a controller also its run, the step's frame, the links that switched at the step and the tooltips."""
        s, replay = at(state)
        before = (s.loads((), state.t)["load"] / GBPS).tolist()
        shown = state.panels()
        runs = replay.runs_at(state.t, [name for _, name, _ in shown if name != MANUAL]) if replay else {}
        out = []
        for side, name, off in shown:
            p = {"side": side, "name": name, "before": before, "state": state}
            if name == MANUAL:
                p["result"] = s.loads(off, state.t, one_way=True)
            elif name in replay.failed:
                p["result"], p["failed"] = s.loads((), state.t, one_way=True), replay.failed[name]
            elif name not in runs:  # before the controllers' first step
                p["result"], p["first"] = s.loads((), state.t, one_way=True), replay.first
            else:
                run = p["run"] = runs[name]
                frame = p["frame"] = run.frames[state.t]
                p["result"] = s.loads(frame["down"], state.t, one_way=True)
                previous = run.frames.get(state.t - 1)
                p["changed"] = frame["down"] ^ previous["down"] if previous else frozenset()
                p["notes"] = _notes(frame, state.t, cable_of, len(sim.links))
            p["result"]["cables"] = cable_list(s, p["result"])
            out.append(p)
        return out

    def draw(p, paper=False):
        state, manual = p["state"], p["name"] == MANUAL
        click = None
        if manual and not paper:
            key = "off" if p["side"] == "left" else "off_right"
            click = lambda k: state.query(**{key: tuple(sorted(set(getattr(state, key)) ^ {k}))})
        elif "run" in p and not paper:  # posted to /switch: switches the link's cable by hand in the run
            click = lambda k: f"/switch{state.query()[1:]}&panel={p['side']}&link={k}"
        return render(p["result"], p["before"], top * state.scale, where, paper, click, p.get("changed"),
                      p.get("notes"), None if manual else p["name"], "" if paper else f"-{p['side']}")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path not in ("/", "/map.svg", "/table.svg"):
                return self.send_error(404)
            query = parse_qs(url.query, keep_blank_values=True)
            try:
                state = parse_state(query, start, steps, len(sim.links), names)
                side = query.get("panel", ["left"])[0]
                if side not in ("left", "right") or (side == "right" and not state.right):
                    raise ValueError("panel must be left, or right when the page shows two")
            except ValueError as e:
                return self.fail(400, str(e))
            with lock:
                try:
                    shown = panels(state)
                    if url.path == "/":
                        for p in shown:
                            p["svg"] = draw(p)
                        when = times[state.t] if times else "5 min each"
                        if state.scale not in charts:
                            charts[state.scale] = chart(series, state.scale, where["width"], times, index, splits)
                        body = page(shown, state, steps, title, where["width"], names, when, slug, len(sim.cables),
                                    charts[state.scale])
                        kind = "text/html; charset=utf-8"
                    else:
                        p = next(p for p in shown if p["side"] == side)
                        body = draw(p, paper=True) if url.path == "/map.svg" else table_svg(p["result"])
                        kind = "image/svg+xml"
                except Exception as e:  # e.g. a controller that fails: say so on the page, details in the terminal
                    traceback.print_exc()
                    return self.fail(500, f"{type(e).__name__}: {e}")
            body = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            """/switch?<the page's query>&panel=left|right&link=k: switch the cable of one-way link k by hand at
            step t in the run of that panel's controller (ntf.evaluation.replay.Replay.switch)."""
            url = urlsplit(self.path)
            if url.path != "/switch":
                return self.send_error(404)
            query = parse_qs(url.query, keep_blank_values=True)
            try:
                state = parse_state(query, start, steps, len(sim.links), names)
                name = {"left": state.left, "right": state.right}.get(query.get("panel", ["left"])[0])
                if not name or name == MANUAL:
                    raise ValueError("only a controller's panel switches links by hand this way")
                link = parse_off(query.get("link", [""])[0], len(sim.links))
                if len(link) != 1:
                    raise ValueError("link must be one one-way link id")
            except ValueError as e:
                return self.fail(400, str(e))
            with lock:
                try:
                    at(state)[1].switch(state.t, name, cable_of[link[0]])
                except ValueError as e:
                    return self.fail(400, str(e))
                except Exception as e:
                    traceback.print_exc()
                    return self.fail(500, f"{type(e).__name__}: {e}")
            self.send_response(204)
            self.end_headers()

        def fail(self, code, message):
            # the message also goes in the status line, which must be one line of latin-1
            self.send_error(code, " ".join(message.split()).encode("latin-1", "replace").decode("latin-1"))

        def log_request(self, code="-", size="-"):
            pass  # Play asks for several steps a second; errors are still printed

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_port}{start.query().replace(f'?t={start.t}&', '?')}"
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


def parse_minutes(text):
    """'10' -> 10.0, a delay in minutes from 0 to MAX_DELAY."""
    try:
        minutes = float(text)
    except ValueError:
        raise ValueError("delays must be numbers of minutes") from None
    if not 0 <= minutes <= MAX_DELAY:  # also refuses nan
        raise ValueError(f"delays must be from 0 to {MAX_DELAY} minutes")
    return minutes


def parse_panel(text, controllers, empty=False):
    """What runs a panel: MANUAL, one of `controllers`, or (empty=True) "" for no panel."""
    if text == MANUAL or text in controllers or (empty and text == ""):
        return text
    choices = [MANUAL] + list(controllers) + (["nothing"] if empty else [])
    raise ValueError(f"a panel shows one of: {', '.join(choices)}")


def parse_state(query, default, steps, links, controllers):
    """The page's query (from parse_qs) -> State; what it leaves out is taken from `default`."""
    def get(name, parse):
        return parse(query[name][0]) if name in query else getattr(default, name)

    return State(get("t", lambda v: parse_step(v, steps)), get("scale", parse_scale),
                 get("left", lambda v: parse_panel(v, controllers)),
                 get("right", lambda v: parse_panel(v, controllers, empty=True)),
                 tuple(get("off", lambda v: parse_off(v, links))), tuple(get("off_right", lambda v: parse_off(v, links))),
                 get("sleep", parse_minutes), get("wake", parse_minutes))


def render(result, before, top, where, paper=False, click=None, changed=None, notes=None, label=None, uid=""):
    """The map of one step as SVG, from a result with its cable list.

    before: Gbps per link with all links on. top: the Gbps of a full-thickness line. where: from layout().
    paper=True: white background and no shadow, for a figure in a paper. click: one-way link id -> the page URL that
    switches it (manual panels on screen; none: no click links). For a controller's panel: changed, the one-way links
    that switched at this step (drawn with a halo); notes, link id -> its state in the tooltip; label, its name.
    uid: added to the ids of its shading and shadow, so that two maps on one page keep their own. Everything that
    changes from step to step is in the group of class "dyn"; the page swaps only that.
    """
    th = PAPER if paper else SCREEN
    xy, width, height = where["xy"], where["width"], where["height"]
    widest = top or 1
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'font-family="system-ui, -apple-system, Helvetica, Arial, sans-serif" font-size="13" fill="{th["text"]}">',
           f'<defs><radialGradient id="bg{uid}" cx="50%" cy="45%" r="75%">'
           f'<stop offset="0" stop-color="{th["glow"]}"/><stop offset="1" stop-color="{th["bg"]}"/></radialGradient>'
           f'<filter id="lift{uid}"><feDropShadow dx="0" dy="6" stdDeviation="8" flood-opacity="0.55"/></filter>'
           '<style>a { cursor: pointer } a:hover { filter: brightness(1.4) }</style></defs>',
           f'<rect width="{width}" height="{height}" fill="url(#bg{uid})"/>']
    if where["outline"]:
        out.append(f'<path d="{where["outline"]}" fill="{th["land"]}" stroke="{th["coast"]}" stroke-linejoin="round"'
                   + ('/>' if paper else f' filter="url(#lift{uid})"/>'))
    out.append('<g class="dyn">')
    lanes = {}  # parallel links between the same two routers sit side by side
    for k, cable in enumerate(result["cables"]):
        a, b = cable["Cable"].split(",")
        lane = lanes[a, b] = lanes.get((a, b), -1) + 1
        halo = th["halo"] if changed and k in changed else None
        out.append(_link(k, xy[a], xy[b], cable, before[k], widest, click(k) if click else None,
                         _colour(cable, th["blue"]), lane, notes[k] if notes else None, halo))
    for name, (x, y) in xy.items():
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{NODE_RADIUS}" fill="{th["text"]}" stroke="{th["bg"]}" '
                   f'stroke-width="2"><title>{escape(name)}</title></circle>')
        if name in where["labels"]:
            city, dx, dy, anchor = where["labels"][name]
            out.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" '
                       f'stroke="{th["bg"]}" stroke-width="3" stroke-linejoin="round" paint-order="stroke">'
                       f'{escape(city)}</text>')
    lost = RED if result["lost_pct"] > 0 else th["text"]
    out += [f'<text x="20" y="32" font-size="15" fill="{th["muted"]}">Links off '
            f'<tspan font-size="20" font-weight="600" fill="{th["text"]}">{result["links_off"]} / {len(result["cables"])}</tspan></text>',
            f'<text x="20" y="60" font-size="15" fill="{th["muted"]}">Traffic lost '
            f'<tspan font-size="20" font-weight="600" fill="{lost}">{result["lost_pct"]:.1f}%</tspan></text>']
    if result["broken"]:
        out.append(f'<text x="20" y="86" font-size="15" font-weight="bold" fill="{RED}">'
                   f'⚠ NETWORK BROKEN: split into {escape(result["groups_text"])}</text>')
    if label:
        out.append(f'<text x="{width - 20}" y="34" text-anchor="end" font-size="20" font-weight="600">'
                   f'{escape(label)}</text>')
    out += _legend(th, height, switched=changed is not None)
    out.append("</g></svg>")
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
// Swap in the new panels instead of reloading the page: faster, and the scroll stays put.
const form = document.querySelector(".controls"), t = form.elements.t;
const play = document.getElementById("play"), speed = document.getElementById("speed");
let latest = 0;
// Resolves to false when the server refuses the change (its reason is shown), else to true.
async function update() {
  if (!form.reportValidity()) return false;
  document.getElementById("shown").value = t.value;
  placeNow();
  form.querySelector("[data-step='-1']").disabled = t.value === t.min;
  form.querySelector("[data-step='1']").disabled = t.value === t.max;
  form.querySelector("[data-all-on]").disabled = !form.elements.off.value && !form.elements.off_right.value;
  const query = "/?" + new URLSearchParams(new FormData(form)), ticket = ++latest;
  const error = document.getElementById("error");
  let response;
  try { response = await fetch(query); }
  catch (failure) { error.textContent = `The simulator does not answer (${failure.message}): is it still running?`; return false; }
  if (ticket !== latest) return true;  // a newer change is already on its way
  if (!response.ok) { error.textContent = `${response.status}: ${response.statusText}`; return false; }
  const doc = new DOMParser().parseFromString(await response.text(), "text/html");
  if (ticket !== latest) return true;
  error.textContent = "";
  swapPanels(doc.getElementById("live"));
  document.getElementById("when").replaceWith(doc.getElementById("when"));
  const chart = doc.getElementById("chart");  // the traffic chart changes with the scale only
  if (chart.dataset.scale !== document.getElementById("chart").dataset.scale) {
    const periods = document.getElementById("chart").classList.contains("periods");
    document.getElementById("chart").replaceWith(chart);
    chart.classList.toggle("periods", periods);
    if (chart.querySelector("#split")) chart.querySelector("#split").checked = periods;
    placeNow();
  }
  remember(query);
  return true;
}
// With the same panels shown, keep each map's background (its shading and the shadowed outline, slow to draw again)
// and the open or closed cable lists, and swap only what changes from step to step.
function swapPanels(fresh) {
  const live = document.getElementById("live");
  const old = live.querySelectorAll("section"), next = fresh.querySelectorAll("section");
  if (live.className !== fresh.className || old.length !== next.length) return live.replaceWith(fresh);
  next.forEach((section, i) => {
    for (const part of [".head", "svg .dyn", "details table"]) old[i].querySelector(part).replaceWith(section.querySelector(part));
  });
}
// The address keeps the page's settings but not the step, which would fill the browser's history while playing.
// Written only when it changes, at most once a second (Safari refuses more than 100 changes in 30 s), and never
// allowed to fail an update.
let address = null, writing = 0;
function remember(query) {
  const params = new URLSearchParams(query.slice(2));
  params.delete("t");
  address = "/?" + params;
  writing ||= setTimeout(() => {
    writing = 0;
    if (address === location.pathname + location.search) return;
    try { history.replaceState(null, "", address); } catch (failure) { console.warn(failure); }
  }, 1000);
}
form.addEventListener("input", update);
form.addEventListener("submit", event => { event.preventDefault(); update(); });
form.addEventListener("click", event => {
  const step = event.target.dataset.step;
  if (step) { t.value = Number(t.value) + Number(step); update(); }
  if ("allOn" in event.target.dataset) { form.elements.off.value = form.elements.off_right.value = ""; update(); }
});
// A click on a line: in a manual panel its link carries that panel's new off set; in a controller's panel it switches
// the link's cable by hand at this step (POST /switch), and the panels are fetched again.
document.addEventListener("click", async event => {
  const link = event.target.closest("#live svg a[href]");
  if (!link) return;
  event.preventDefault();
  const url = new URL(link.getAttribute("href"), location.href);
  if (url.pathname === "/switch") {
    const response = await fetch(url, {method: "POST"});
    if (!response.ok) {
      document.getElementById("error").textContent = `${response.status}: ${response.statusText}`;
      return;
    }
  } else {
    for (const name of ["off", "off_right"]) form.elements[name].value = url.searchParams.get(name) ?? "";
  }
  update();
});
// The traffic chart: a bar at the step shown, a crosshair and tooltip on hover, a click goes to the bin's peak.
function chartParts() {
  const box = document.getElementById("chart"), svg = box.querySelector("svg");
  box.bins ??= JSON.parse(box.querySelector("script").textContent);  // [first, end, peak step, peak, over, time]
  return {box, svg, bins: box.bins, x0: Number(svg.dataset.x0), x1: Number(svg.dataset.x1),
          steps: Number(svg.dataset.steps)};
}
function xOf(c, step) { return c.x0 + (c.x1 - c.x0) * (step + 0.5) / c.steps; }
function placeNow() {
  const c = chartParts();
  c.svg.querySelector(".now").setAttribute("transform", `translate(${xOf(c, Number(t.value))} 0)`);
}
function binAt(c, event) {
  const box = c.svg.getBoundingClientRect();
  const x = (event.clientX - box.left) * c.svg.viewBox.baseVal.width / box.width;
  const step = Math.floor((x - c.x0) / (c.x1 - c.x0) * c.steps);
  if (step < 0 || step >= c.steps) return null;
  let lo = 0, hi = c.bins.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (c.bins[mid][0] <= step) lo = mid; else hi = mid - 1; }
  return c.bins[lo];
}
function line(text, className) {
  const div = document.createElement("div");
  div.textContent = text;
  if (className) div.className = className;
  return div;
}
document.addEventListener("pointermove", event => {
  const c = chartParts(), tip = c.box.querySelector(".tip"), cross = c.svg.querySelector(".cross");
  const bin = c.box.hovered = event.target.closest("#chart .hit") ? binAt(c, event) : null;
  if (!bin) { tip.hidden = true; cross.setAttribute("visibility", "hidden"); return; }
  const [first, end, peak, value, over, time] = bin, x = xOf(c, (first + end - 1) / 2);
  cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.setAttribute("visibility", "visible");
  const strong = document.createElement("strong");
  strong.textContent = `${value} Gbps`;
  tip.replaceChildren(strong, line(`highest at step ${peak}${time ? " · " + time : ""}`));
  if (over) tip.append(line("a link over capacity with every link on", "lost"));
  if (c.box.classList.contains("periods")) {
    const names = {train: "training", val: "validation", test: "test"};
    const period = Object.entries(JSON.parse(c.svg.dataset.periods)).find(([, [a, b]]) => a <= peak && peak < b);
    tip.append(line(period ? `in the ${names[period[0]]} period` : "outside the training, validation and test periods"));
  }
  tip.append(line("Click to go there"));
  tip.hidden = false;
  const area = c.box.getBoundingClientRect(), left = event.clientX - area.left;
  tip.style.top = `${event.clientY - area.top + 14}px`;
  tip.style.left = `${left + tip.offsetWidth + 16 > area.width ? left - tip.offsetWidth - 12 : left + 12}px`;
});
document.addEventListener("change", event => {
  if (event.target.id === "split") document.getElementById("chart").classList.toggle("periods", event.target.checked);
});
document.addEventListener("click", event => {
  if (!event.target.closest("#chart .hit")) return;
  // the bin the tooltip shows: a click's position is rounded to whole pixels, which can fall in the next bin
  const c = chartParts(), bin = c.box.hovered ?? binAt(c, event);
  if (!bin) return;
  t.value = bin[2];
  update();
});
placeNow();
// Play: one step after another, each shown before the next is asked for, at most `speed` a second.
let playing = 0, plays = 0;
function stop() { playing = 0; play.textContent = "▶ Play"; }
async function tick(id) {
  if (playing !== id) return;
  if (Number(t.value) >= Number(t.max)) return stop();
  t.value = Number(t.value) + 1;
  const begun = performance.now();
  let ok;
  try { ok = await update(); }
  catch (failure) { ok = false; document.getElementById("error").textContent = String(failure); }
  if (playing !== id) return;
  if (!ok) return stop();
  setTimeout(() => tick(id), Math.max(0, 1000 / Number(speed.value) - (performance.now() - begun)));
}
play.addEventListener("click", () => {
  if (playing) return stop();
  playing = ++plays;
  play.textContent = "❚❚ Pause";
  tick(playing);
});
"""


def page(panels, state, steps, title, width, controllers, when, slug, cables, traffic_chart):
    """The HTML page of `state` (steps in all): the controls, the traffic over time (`traffic_chart`, from chart()),
    then each panel of `panels` (from show) with its map (`width` px) and cable list. controllers: the names a panel
    can show; when: the time of step state.t; slug: the network's name in saved files; cables: how many the network
    has."""
    def options(choices, chosen):
        return "".join(f'<option value="{escape(v)}"{" selected" if v == chosen else ""}>{escape(text)}</option>'
                       for v, text in choices)

    every = [(MANUAL, "Manual (click links)")] + [(c, c) for c in controllers]
    t = state.t
    live = "".join(_section(p, state, slug, cables, single=len(panels) == 1) for p in panels)
    return f"""<!DOCTYPE html>
<html lang="en"><meta charset="utf-8"><title>{escape(title)} simulator</title>
<style>
body {{ font-family: system-ui, -apple-system, Helvetica, Arial, sans-serif; margin: 24px 16px;
        background: {SCREEN["bg"]}; color: {SCREEN["text"]}; }}
.top, #live {{ max-width: {max(width, 1000)}px; margin: 0 auto; }}
#live.two {{ max-width: {2 * width + 32}px; display: grid; grid-template-columns: 1fr 1fr; gap: 32px; }}
h1 {{ font-size: 22px; font-weight: 600; margin: 0 0 4px; }}
p {{ color: {SCREEN["muted"]}; }}
#error {{ color: {RED}; font-weight: 600; }}
.save {{ color: {SCREEN["text"]}; text-decoration: none; padding: 6px 12px; border-radius: 8px;
         border: 1px solid #334155; background: #16213a; white-space: nowrap; }}
.save:hover {{ border-color: {SCREEN["blue"]}; }}
.head {{ display: flex; align-items: center; gap: 8px 12px; flex-wrap: wrap; margin: 0 0 10px; }}
.head h2 {{ font-size: 18px; font-weight: 600; margin: 0; }}
.head .about {{ color: {SCREEN["muted"]}; font-size: 14px; flex: 1 1 260px; }}
svg {{ width: 100%; height: auto; border-radius: 14px; border: 1px solid #1e293b; box-shadow: 0 10px 30px #0008; }}
details {{ margin-top: 24px; }}
summary {{ font-weight: 600; cursor: pointer; padding-bottom: 8px; }}
table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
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
.row {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }}
.row input[type=range] {{ flex: 1; accent-color: {SCREEN["blue"]}; }}
.row input[type=number], .row select {{ padding: 6px 8px; border-radius: 8px; border: 1px solid #334155; font: inherit;
                                        background: {SCREEN["bg"]}; color: {SCREEN["text"]}; }}
.row input[type=number] {{ width: 5em; }}
.row span {{ color: {SCREEN["muted"]}; white-space: nowrap; font-variant-numeric: tabular-nums; }}
button.save {{ font: inherit; cursor: pointer; }}
.save:disabled {{ opacity: 0.4; cursor: default; border-color: #334155; }}
#chart {{ position: relative; margin: 0 0 16px; padding: 12px 18px 8px; border: 1px solid #1e293b; border-radius: 14px;
          background: {SCREEN["glow"]}; }}
#chart svg {{ display: block; border: none; border-radius: 0; box-shadow: none; }}
#chart .hit {{ cursor: pointer; }}
.chart-head {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 16px; margin: 0 0 6px; font-size: 14px;
               color: {SCREEN["muted"]}; }}
.chart-head strong {{ color: {SCREEN["text"]}; font-weight: 600; }}
.key::before, .tip .lost::before {{ content: ""; display: inline-block; width: 14px; height: 5px; margin-right: 6px;
                                    background: {RED}; vertical-align: middle; }}
.tip {{ position: absolute; pointer-events: none; padding: 8px 10px; border: 1px solid #334155; border-radius: 8px;
        background: {SCREEN["bg"]}; box-shadow: 0 6px 18px #0008; font-size: 13px; color: {SCREEN["muted"]};
        white-space: nowrap; }}
.tip strong {{ display: block; color: {SCREEN["text"]}; font-size: 16px; font-weight: 600; }}
.tip div {{ margin-top: 2px; }}
#chart:not(.periods) .bands {{ display: none; }}
.toggle {{ cursor: pointer; }}
.toggle input {{ accent-color: {SCREEN["blue"]}; vertical-align: middle; margin: 0 4px 0 0; }}
</style>
<div class="top">
<header><h1>{escape(title)} simulator</h1></header>
<p>Click a line in a manual panel to switch that link (that direction only) on or off. A controller's panel shows the
links it puts to sleep: press Play to watch it run, with a halo around each link that switched at that step; click a
line there to switch its cable by hand and see what the controller does next. Hover a line for details. The saved
maps and tables are white-background SVGs, ready for a paper.</p>
<form class="controls" action="/">
<label for="t">Time</label>
<div class="row"><button type="button" class="save" data-step="-1"{" disabled" if t == 0 else ""}>◀ 5 min</button>
<input id="t" type="range" name="t" min="0" max="{steps - 1}" value="{t}">
<button type="button" class="save" data-step="1"{" disabled" if t == steps - 1 else ""}>5 min ▶</button>
<span>Step <output id="shown">{t}</output> / {steps - 1} · <span id="when">{escape(when)}</span></span></div>
<label for="play">Play</label>
<div class="row"><button type="button" class="save" id="play">▶ Play</button>
<select id="speed" aria-label="Speed">{options([(str(v), f"{v} steps a second") for v in (1, 2, 4, 8, 16)], "4")}</select>
<span>the controllers decide every step as time moves on</span></div>
<label for="scale">Traffic scale</label>
<div class="row"><input id="scale" type="number" name="scale" min="0" max="{MAX_SCALE}" step="any" value="{state.scale:g}">
<span>× the traffic in the data</span></div>
{_delays(state) if controllers else ""}
<label for="left">Panels</label>
<div class="row"><select id="left" name="left">{options(every, state.left)}</select>
<span>side by side with</span><select name="right" aria-label="Side by side with">{options([("", "nothing")] + every, state.right)}</select></div>
<label>Links</label>
<div class="row"><button type="button" class="save" data-all-on{" disabled" if not (state.off or state.off_right) else ""}>Turn all links back on</button>
<span>in the manual panels</span></div>
<input type="hidden" name="off" value="{_off_param(state.off)}">
<input type="hidden" name="off_right" value="{_off_param(state.off_right)}"></form>
{traffic_chart}
<p id="error"></p>
</div>
<div id="live" class="{"one" if len(panels) == 1 else "two"}">{live}</div>
<script>{SCRIPT}</script>
</html>"""


def _delays(state):
    """The controls of the delays of the controllers' runs."""
    about = ("A cable asked to sleep still carries traffic this long; one asked to wake carries none this long. In "
             f"whole {STEP_MINUTES}-minute steps: sleeping rounds down, waking up. Changing them restarts the "
             "controllers' runs; a policy trained with delays runs only under its own.")
    return (f'<label for="sleep">Delays</label>\n<div class="row" title="{escape(about)}">'
            f'<input id="sleep" type="number" name="sleep" min="0" max="{MAX_DELAY}" step="{STEP_MINUTES}" '
            f'value="{state.sleep:g}"><span>min to sleep</span>'
            f'<input type="number" name="wake" aria-label="Minutes to wake" min="0" max="{MAX_DELAY}" '
            f'step="{STEP_MINUTES}" value="{state.wake:g}"><span>min to wake · controller panels only</span></div>')


def _section(p, state, slug, cables, single):
    """One panel of the page: its name, what its controller has done so far, save links, map and cable list."""
    name = p["name"]
    file = f"{slug}-{''.join(ch if ch.isalnum() else '-' for ch in name.lower())}"
    if name == MANUAL:
        heading, about, file = "Manual", "Click a line to switch that link on or off.", slug
    elif "failed" in p:
        heading, about = name, f"Cannot run with these settings: {p['failed']}. Every link is shown on."
    elif "first" in p:
        heading, about = name, (f"Every link on: the controllers start at step {p['first']}, the first with "
                                f"forecasts for all of them.")
    else:
        run, s = p["run"], p["run"].summary(state.t)
        heading = name
        about = (f"Running since step {run.start}, every link on then. Over its {s['steps']} steps: "
                 f"{s['asleep']:.1f} of {cables} cables asleep on average, {s['lost_pct']:.3f}% of the traffic lost, "
                 f"{s['switches']} switches ({s['flaps']} within an hour of the cable's previous one)"
                 + (f", {s['by_hand']} of them by hand." if s["by_hand"] else ".")
                 + " Click a line to switch its cable by hand at this step."
                 if s["steps"] else f"Starts here with every link on; it decides from the next step on.")
    query = escape(state.query()[2:] + f"&panel={p['side']}")
    header = ('<th class="name">Source</th><th></th><th class="name">Destination</th>'
              + "".join(f"<th>{escape(c)}</th>" for c in COLUMNS[1:]))
    rows = "".join(f'<tr class="{c["On/off"]}">'
                   + '<td class="name">{}</td><td class="arrow">→</td><td class="name">{}</td>'.format(
                       *map(escape, c["Cable"].split(",")))
                   + "".join(f"<td>{_fmt(v)}</td>" for v in list(c.values())[1:]) + "</tr>"
                   for c in p["result"]["cables"])
    return f"""<section class="panel">
<div class="head"><h2>{escape(heading)}</h2><span class="about">{escape(about)}</span>
<a class="save" href="/map.svg?{query}" download="{escape(file)}-map.svg">Save map</a>
<a class="save" href="/table.svg?{query}" download="{escape(file)}-cables.svg">Save table</a></div>
{p["svg"]}
<details{" open" if single else ""}><summary>Cable list</summary>
<table><tr>{header}</tr>{rows}</table></details></section>"""


def _notes(frame, t, cable_of, links):
    """Per one-way link, its state at step t under a controller (a frame of ntf.evaluation.replay.Run), for the
    tooltip. cable_of: one-way link id -> its cable's name."""
    notes = []
    for k in range(links):
        if cable_of[k] in frame["forced"]:
            notes.append(("Off" if k in frame["down"] else "On")
                         + ": switched by hand at this step (click to give it back to the controller)")
        elif k in frame["switch_in"]:
            later = t + frame["switch_in"][k]
            notes.append(f"Off, waking up: carries traffic again from step {later}" if k in frame["down"]
                         else f"On, going to sleep: carries no traffic from step {later}")
        elif k in frame["down"]:
            notes.append("Off (asleep)")
        elif cable_of[k] in frame["asked"] and cable_of[k] not in frame["off"]:
            notes.append("On: asked to sleep, kept on by the connectivity repair")
        else:
            notes.append("On")
        notes[-1] += "\nClick: switch its cable by hand at this step, in place of the controller"
    return notes


def traffic(sim, chunk=512):
    """Per step, with every link on, at traffic scale 1: the traffic between routers (Gbps; a router's traffic to
    itself left out) and the busiest link's load / capacity before any loss (so at scale s a link is over capacity
    where s times it is above 1). Read `chunk` steps at a time, so a memory-mapped matrix is never loaded whole."""
    route = sim._route(frozenset())
    total, busiest = [], []
    for a in range(0, len(sim.od), chunk):
        od = np.ascontiguousarray(sim.od[a:a + chunk], dtype=float)
        flat = od.reshape(len(od), -1)
        load = fast.loads(route, flat) if "order" in route else (route["R"] @ flat.T).T
        total.append((flat.sum(axis=1) - np.trace(od, axis1=1, axis2=2)) / GBPS)
        busiest.append((load / sim.capacity).max(axis=1))
    return np.concatenate(total), np.concatenate(busiest)


def chart(series, scale, width, times=None, index=None, splits=None):
    """The traffic over time as an HTML block: one point per bin of steps (the highest traffic in it), a red tick
    under every bin where a link is over capacity with every link on at traffic scale `scale`, a bar at the step
    shown (placed by the page's script), and per bin, for the tooltip and clicks, its steps, peak step, peak and time.
    series: from traffic(). width: the page's map width. times: each step's time as text; index: as datetimes.
    splits: as for show(); the first is drawn as shaded periods under the line, shown by a toggle."""
    total, busiest = series
    steps = len(total)
    vw = max(width, 1000) - 38  # the controls' width, inside the card's padding
    left, right, top, height = 44, 10, 10, 110
    x0, x1 = left, vw - right
    edges = np.unique(np.linspace(0, steps, min(steps, int(x1 - x0)) + 1).round().astype(int))
    starts, ends = edges[:-1], edges[1:]
    peak = np.array([a + int(np.argmax(total[a:b])) for a, b in zip(starts, ends)])
    high = total[peak] * scale
    over = np.maximum.reduceat(busiest, starts) * scale > 1 + 1e-9
    congested = int((busiest * scale > 1 + 1e-9).sum())
    step, ymax = _nice(high.max())
    base = top + height

    def x(s):
        return x0 + (x1 - x0) * (s + 0.5) / steps

    def y(v):
        return base - height * v / ymax

    xs = x((starts + ends - 1) / 2)
    line = "M" + " L".join(f"{a:.1f} {y(v):.1f}" for a, v in zip(xs, high))
    periods, toggle = {}, ""
    if splits:
        whose, periods = splits[0]
        differ = any(other != periods for _, other in splits[1:])
        toggle = (f'<label class="toggle"><input type="checkbox" id="split"> Show the training, validation and test '
                  f'periods of {escape(whose)}{" (the other runs have their own)" if differ else ""}</label>')
    out = [f'<svg viewBox="0 0 {vw} {base + 30}" data-x0="{x0}" data-x1="{x1}" data-steps="{steps}" '
           f"data-periods='{json.dumps({k: list(v) for k, v in periods.items()})}' "
           f'font-family="system-ui, -apple-system, Helvetica, Arial, sans-serif" font-size="11" '
           f'role="img" aria-label="Traffic between routers over time">']
    for k in range(round(ymax / step) + 1):
        v = round(k * step, 9)
        out.append(f'<line x1="{x0}" y1="{y(v):.1f}" x2="{x1}" y2="{y(v):.1f}" stroke="{"#334155" if k == 0 else "#1e293b"}"/>'
                   f'<text x="{x0 - 8}" y="{y(v) + 4:.1f}" text-anchor="end" fill="{SCREEN["muted"]}" '
                   f'font-variant-numeric="tabular-nums">{v:g}</text>')
    bands = []  # the periods, under the line: shades of the text colour, named at their top left
    for key, name, shade in (("train", "training", 0.05), ("val", "validation", 0.11), ("test", "test", 0.18)):
        a, b = periods.get(key, (0, 0))
        if b > a:
            left, right = x(a - 0.5), x(b - 0.5)
            bands.append(f'<rect x="{left:.1f}" y="{top}" width="{right - left:.1f}" height="{height}" '
                         f'fill="{SCREEN["text"]}" fill-opacity="{shade}"/>'
                         f'<line x1="{left:.1f}" y1="{top}" x2="{left:.1f}" y2="{base}" stroke="{SCREEN["muted"]}"/>'
                         + (f'<text x="{left + 5:.1f}" y="{top + 12}" fill="{SCREEN["text"]}" stroke="{SCREEN["glow"]}" '
                            f'stroke-width="3" paint-order="stroke">{name}</text>' if right - left > 7 * len(name) else ""))
    if bands:
        out.append(f'<g class="bands">{"".join(bands)}</g>')
    out.append(f'<path d="{line} L{xs[-1]:.1f} {base} L{xs[0]:.1f} {base}Z" fill="{SCREEN["blue"]}" fill-opacity="0.1"/>'
               f'<path d="{line}" fill="none" stroke="{SCREEN["blue"]}" stroke-width="2" stroke-linejoin="round" '
               f'stroke-linecap="round"/>')
    for run in np.split(np.flatnonzero(over), np.flatnonzero(np.diff(np.flatnonzero(over)) > 1) + 1):
        if len(run):
            a, b = x(starts[run[0]] - 0.5), x(ends[run[-1]] - 0.5)
            out.append(f'<rect x="{a:.1f}" y="{base + 3}" width="{max(b - a, 2):.1f}" height="5" fill="{RED}"/>')
    last = -math.inf
    for s, text in _time_ticks(steps, index):
        if x(s) - last >= 64 and x(s) <= x1 - 20:
            last = x(s)
            out.append(f'<line x1="{x(s):.1f}" y1="{base}" x2="{x(s):.1f}" y2="{base + 12}" stroke="#334155"/>'
                       f'<text x="{x(s) + 4:.1f}" y="{base + 24}" fill="{SCREEN["muted"]}">{escape(text)}</text>')
    out.append(f'<line class="cross" y1="{top}" y2="{base}" stroke="{SCREEN["muted"]}" visibility="hidden"/>'
               f'<g class="now"><line y1="{top - 6}" y2="{base + 10}" stroke="{SCREEN["text"]}" stroke-width="2"/>'
               f'<polygon points="-5,{top - 10} 5,{top - 10} 0,{top - 3}" fill="{SCREEN["text"]}"/></g>'
               f'<rect class="hit" x="{x0}" y="{top - 10}" width="{x1 - x0}" height="{height + 30}" fill="transparent"/>'
               '</svg>')
    bins = [[int(a), int(b), int(p), f"{v:.3g}", bool(o), times[p] if times else ""]
            for a, b, p, v, o in zip(starts, ends, peak, high, over)]
    minutes = 5 * steps / len(starts)
    span = f"about {minutes / 60:.0f} h" if minutes >= 90 else f"about {minutes:.0f} min" if minutes >= 7.5 else "5 min"
    lost = (f"{congested} steps where a link is over capacity with every link on (traffic lost), at ×{scale:g}"
            if congested else f"no step with a link over capacity with every link on, at ×{scale:g}")
    return (f'<div id="chart" data-scale="{scale:g}"><div class="chart-head"><strong>Traffic between routers, '
            f'Gbps</strong><span>Each point is the highest in {span}; click to go there. The white bar is the step '
            f'shown.</span><span class="key">{lost}</span>{toggle}</div>{"".join(out)}<div class="tip" hidden></div>'
            f'<script type="application/json">{json.dumps(bins)}</script></div>')


def _nice(top, ticks=4):
    """(tick step, axis top) for values up to `top`: a step of 1, 2, 2.5 or 5 times a power of ten."""
    if top <= 0:
        return 1, 1
    raw = top / ticks
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)
    return step, math.ceil(top / step - 1e-9) * step


def _time_ticks(steps, index):
    """(step, label) for the time axis: from the steps' datetimes if known, else counted in 5-minute steps."""
    if index is not None:
        import pandas as pd
        days = (index[-1] - index[0]) / pd.Timedelta(days=1)
        freq, form = (("MS", "%b %Y") if days > 90 else ("W-MON", "%-d %b") if days > 14
                      else ("D", "%-d %b") if days > 2 else ("6h", "%H:%M"))
        dates = pd.date_range(index[0].floor("D"), index[-1], freq=freq)
        return [(int(index.searchsorted(d)), d.strftime(form)) for d in dates if d >= index[0]]
    day = 288
    if steps <= 3 * day:
        return [(s, f"{s // 12} h") for s in range(0, steps, 72)]
    every = next(d for d in (1, 2, 7, 14, 30, 60, 90, 180, 365) if steps / day / d <= 12)
    return [(s, f"day {s // day}") for s in range(0, steps, every * day)]


def _xy(lat, lon):
    return (lon - WEST) * PX_PER_DEGREE * X_STRETCH, TOP + (NORTH - lat) * PX_PER_DEGREE


def _off_param(off):
    return ",".join(str(k) for k in sorted(off))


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


def _link(k, start, end, cable, before, scale, href, colour, lane=0, note=None, halo=None):
    """One one-way link: a line on the right-hand side of travel with a half-arrow, its tooltip and click target.
    lane: how many parallel links in the same direction lie between it and the centre line. note: its state in the
    tooltip (default on/off and how to switch it). halo: the colour of a halo around the line, if any."""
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
           + (note or f"{state.capitalize()} (click to switch {'off' if state == 'on' else 'on'})")
           + ("\nSwitched at this step" if halo else ""))
    glow = (f'<polyline points="{at(a, centre)} {at(b, centre)}" stroke="{halo}" stroke-opacity="0.55" '
            f'stroke-width="{width + 8:.1f}" stroke-linecap="round" fill="none"/>' if halo else "")
    return (f'<a{f' href="{escape(href)}"' if href else ""}><title>{escape(tip)}</title>'
            f'<polyline points="{at(a, side + hit / 2)} {at(b, side + hit / 2)}" stroke="transparent" stroke-width="{hit:.1f}"/>'
            + glow +
            f'<polyline points="{at(a, centre)} {at(b, centre)}" stroke="{colour}" '
            f'stroke-width="{width:.1f}" stroke-linecap="round"{dash} fill="none"/>'
            f'<polygon points="{at(mid + s, 1.5)} {at(mid - s, 1.5)} {at(mid - s, outer)}" fill="{colour}"/></a>')


def _legend(th, height, switched=False):
    """The key at the bottom of the map; switched: with the halo of a link that switched at this step."""
    y = height - LEGEND + 16
    items = [(16, th["blue"], "", f"under {BLUE_BELOW}% full"), (166, ORANGE, "", f"{BLUE_BELOW}–{RED_ABOVE}% full"),
             (306, RED, "", f"over {RED_ABOVE}% full (traffic lost)"), (546, GREY, ' stroke-dasharray="5 4"', "off")]
    out = [f'<line x1="{x}" y1="{y}" x2="{x + 28}" y2="{y}" stroke="{c}" stroke-width="4" stroke-linecap="{'butt' if d else 'round'}"{d}/>'
           f'<text x="{x + 36}" y="{y + 4}">{t}</text>' for x, c, d, t in items]
    if switched:
        out.append(f'<line x1="626" y1="{y}" x2="654" y2="{y}" stroke="{th["halo"]}" stroke-opacity="0.55" '
                   f'stroke-width="12" stroke-linecap="round"/><line x1="626" y1="{y}" x2="654" y2="{y}" '
                   f'stroke="{th["blue"]}" stroke-width="4" stroke-linecap="round"/>'
                   f'<text x="662" y="{y + 4}">switched at this step</text>')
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


def main(argv=None):
    import argparse
    from ntf.simulator.simulator import ISP, Simulator, abilene, isp
    p = argparse.ArgumentParser(description="The simulator as an interactive map in the browser (see the module's "
                                            "docstring). Ctrl+C stops it.")
    p.add_argument("network", nargs="?", default="abilene", type=str.lower, choices=["abilene", "switch", "surf"])
    p.add_argument("date", nargs="?", default=None,
                   help="the step to open at (UTC), e.g. 2024-04-03; without --agent, SWITCH and SURF load one day "
                        "from it")
    p.add_argument("--agent", action="append", default=[], metavar="CONTROLLER",
                   help="hypnos, all-on, or a run directory of ntf.rl.train (its best_model; a .zip in it picks that "
                        "model); repeat for more. The page opens with the first; a second panel side by side is "
                        "chosen there")
    p.add_argument("--scale", type=float, default=None,
                   help="traffic scale to open at (default: the first RL run's, else 1); the page can change it")
    p.add_argument("--sleep-minutes", type=float, default=None,
                   help="simulator delay of the controllers' runs to open with: a cable asked to sleep carries traffic "
                        "this much longer (default: the first RL run's, else 0); the page can change it")
    p.add_argument("--wake-minutes", type=float, default=None,
                   help="a cable asked to wake carries nothing this much longer (default: the first RL run's, else 0); "
                        "the page can change it")
    p.add_argument("--port", type=int, default=0, help="default: any free port")
    a = p.parse_args(argv)
    print(f"Loading {a.network.upper()} from this computer ...", flush=True)
    if not a.agent:
        if a.sleep_minutes is not None or a.wake_minutes is not None:
            p.error("delays only matter to controllers (--agent): the manual map shows each step without them")
        if a.network == "abilene":
            sim = Simulator(**abilene())
        else:
            sim = Simulator(**isp(ISP / a.network.upper(), a.date))
        sim.scale = 1.0 if a.scale is None else a.scale
        return show(sim, port=a.port, title=None if a.network == "abilene" else f"{a.network.upper()} (stand-in demand)")

    from ntf.evaluation.replay import from_spec, load, split
    from ntf.rl.environment import build, cable_names
    try:
        agents = [from_spec(spec, a.network) for spec in a.agent]
    except ValueError as e:
        p.error(str(e))
    runs = [trained for _, _, trained in agents if trained]
    own = runs[0] if runs else {"scale": 1.0, "sleep_minutes": 0.0, "wake_minutes": 0.0}  # the defaults
    data, od_bps = load(a.network)
    sim, _ = build(data, rerouted=False, od_bps=od_bps,
                   sleep_minutes=own["sleep_minutes"] if a.sleep_minutes is None else a.sleep_minutes,
                   wake_minutes=own["wake_minutes"] if a.wake_minutes is None else a.wake_minutes)
    every = set(cable_names(sim))
    named, splits = {}, []
    for (name, agent, trained), spec in zip(agents, a.agent):
        if trained and not set(trained["names"]) <= every:
            p.error(f"{spec} controls cables this {a.network} network does not have")
        base, k = name, 1
        while name in named:  # the same controller twice, e.g. two models of one run
            k += 1
            name = f"{base} ({k})"
        named[name] = agent
        if trained:
            splits.append((name, split(trained, data.loads.index)))
    sim.scale = own["scale"] if a.scale is None else a.scale
    first = max([trained["first"] for trained in runs], default=0)  # where every run has its forecasts
    t = first
    if a.date:
        import pandas as pd
        t = min(int(data.loads.index.searchsorted(pd.Timestamp(a.date, tz="UTC"))), len(data.loads) - 1)
    delays = f"; delays: {sim.sleep_steps} steps to sleep, {sim.wake_steps} to wake" if max(sim.sleep_steps,
                                                                                           sim.wake_steps) else ""
    print(f"Controllers: {', '.join(named)}{delays}", flush=True)
    show(sim, t=t, port=a.port, title={"abilene": "Abilene"}.get(a.network, a.network.upper()), data=data,
         agents=named, first=first, splits=splits)


if __name__ == "__main__":
    main()

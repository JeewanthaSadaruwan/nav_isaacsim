#!/usr/bin/env python
"""StageVLN three-way research demo video (1920x1080, H.264, no audio).

Inputs (all paths relative to this folder):
  config.json            layout, sync and label settings
  metadata/*.json        per-run step/frame/event data (generate with build_metadata.py, then edit as needed)
  ../videos/processed/   the three source MP4s (only cropped regions are used; nothing is stretched)

Synchronisation (config.sync):
  * all runs start on the same frame (common initial observation)
  * the comparison is split into one segment per subtask; inside segment k each run plays its own subtask-k
    steps at `steps_per_second`; a run that ends subtask k early is FROZEN on its last frame (never looped)
    until the slowest run reaches the same subtask boundary
  * optional slow-motion windows (config.sync.slow_motion) slow ALL runs equally, so alignment is preserved
  * callouts come from metadata events (step + optional offset_s, duration_s)

Run:  python create_comparison.py            (needs numpy + Pillow; system ffmpeg/ffprobe)
"""
import json, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "config.json")))
W, H, FPS = CFG["width"], CFG["height"], CFG["fps"]
ORDER = ["ground_truth", "fantasyvln", "stagevln"]

# ---------------------------------------------------------------- style
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BG, PANEL, PANEL2 = (14, 16, 20), (26, 29, 35), (34, 38, 46)
FG, MUTED, FAINT = (235, 237, 240), (150, 156, 166), (88, 94, 104)
GREEN, RED, AMBER = (80, 195, 120), (235, 85, 80), (240, 170, 60)
_fonts = {}


def F(size, bold=False):
    k = (size, bold)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONT_B if bold else FONT_R, size)
    return _fonts[k]


# ---------------------------------------------------------------- layout (computed once)
PW = 600                                   # panel width (all three identical)
PX = [(W - 3 * PW) // 4 * (i + 1) + PW * i for i in range(3)]   # equal gaps
Y_TITLE, H_TITLE = 90, 74
Y_CAM = Y_TITLE + H_TITLE + 4             # camera crop (600 x 440, 1:1 pixels, no scaling)
CAM_W, CAM_H = CFG["source_layout"]["camera_box"][2:]
Y_BAND, H_BAND = Y_CAM + CAM_H + 4, 78     # callout band (never overlaps camera or map)
Y_MAP, H_MAP = Y_BAND + H_BAND + 4, 178    # map row: map (scaled uniformly) + info column
Y_PROG = Y_MAP + H_MAP + 4                 # per-method subtask progress row
Y_BOTTOM = Y_PROG + 34                     # shared instruction / event / timeline area


def text_w(d, s, f):
    return d.textlength(s, font=f)


def fit_text(d, s, f, maxw):
    """shorten with an ellipsis if wider than maxw"""
    if text_w(d, s, f) <= maxw:
        return s
    while s and text_w(d, s + "…", f) > maxw:
        s = s[:-1]
    return s + "…"


def wrap(d, s, f, maxw):
    out, cur = [], ""
    for w_ in s.split():
        t = (cur + " " + w_).strip()
        if text_w(d, t, f) <= maxw:
            cur = t
        else:
            out.append(cur); cur = w_
    return out + ([cur] if cur else [])


# ---------------------------------------------------------------- source video access
def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=width,height,r_frame_rate,nb_read_frames:format=duration", "-of", "json", path],
                       capture_output=True, text=True, check=True)
    j = json.loads(r.stdout); s = j["streams"][0]
    n, d = s["r_frame_rate"].split("/")
    return {"width": s["width"], "height": s["height"], "fps": float(n) / float(d),
            "frames": int(s["nb_read_frames"]), "duration_s": float(j["format"]["duration"])}


def decode(path, box, keep, scale_to=None):
    """decode a cropped region of the frames listed in `keep` -> {frame_index: PIL.Image}"""
    x, y, w, h = box
    vf = f"crop={w}:{h}:{x}:{y}"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    arr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    out = {}
    for f in keep:
        im = Image.fromarray(arr[f])
        out[f] = im.resize(scale_to, Image.LANCZOS) if scale_to else im
    return out


# ---------------------------------------------------------------- run model
class Run:
    def __init__(self, key):
        self.key, self.cfg = key, CFG["methods"][key]
        self.meta = json.load(open(os.path.join(HERE, "metadata", self.cfg["metadata"])))
        self.steps = self.meta["steps"]                     # index 0 = initial observation
        self.n_sub = self.meta["num_subtasks"]
        self.sub = self.meta["subtasks"]
        # step-list indices belonging to each subtask (excluding the initial observation)
        self.seg = [[i for i, s in enumerate(self.steps) if s["step"] > 0 and s["subtask"] == k + 1]
                    for k in range(self.n_sub)]
        self.video = os.path.join(HERE, self.cfg["video"])

    def load_frames(self, map_size):
        keep = sorted({s["frame"] for s in self.steps})
        lay = CFG["source_layout"]
        self.cam = decode(self.video, lay["camera_box"], keep)
        self.map = decode(self.video, lay["map_box"], keep, scale_to=map_size)

    def subtask_marks(self, i):
        """per subtask: 'done_ok' | 'done_fail' | 'active' | 'todo' at step-list index i"""
        step = self.steps[i]["step"]
        marks = []
        for st in self.sub:
            if st["end_step"] is not None and st["end_step"] <= step:
                marks.append("done_ok" if st["completed"] else "done_fail")
            elif self.steps[i]["subtask"] == st["subtask"]:
                marks.append("active")
            else:
                marks.append("todo")
        if all(m != "active" for m in marks):              # nothing active: the next undone subtask is active
            for j, m in enumerate(marks):
                if m == "todo":
                    marks[j] = "active"; break
        return marks


# ---------------------------------------------------------------- timeline
def build_timeline(runs):
    sy = CFG["sync"]
    sps = sy["steps_per_second"]
    tl = []                                    # output frames of the comparison section

    def rate(k, p):
        for w in sy.get("slow_motion", []):
            if w["subtask"] == k + 1 and w["from_step"] <= p < w["to_step"]:
                return w["rate"]
        return 1.0

    def add(idx, frozen, k, slow=1.0, n=1, boundary=False):
        for _ in range(n):
            tl.append({"idx": dict(idx), "frozen": dict(frozen), "seg": k, "slow": slow, "boundary": boundary})

    idx = {r: 0 for r in ORDER}
    add(idx, {r: False for r in ORDER}, 0, n=int(sy["start_hold_s"] * FPS))
    n_sub = runs[ORDER[0]].n_sub
    for k in range(n_sub):
        L = max(len(runs[r].seg[k]) + sy["offset_steps"].get(r, 0) for r in ORDER)
        p = 0.0
        while p < L:
            frozen = {}
            for r in ORDER:
                seg = runs[r].seg[k]
                j = int(p) - sy["offset_steps"].get(r, 0)
                if not seg:
                    frozen[r] = True; continue          # run never reached this subtask: keep last frame
                if j < 0:
                    frozen[r] = False; continue         # offset: wait at the previous frame
                frozen[r] = j >= len(seg)
                idx[r] = seg[min(j, len(seg) - 1)]
            rt = rate(k, p)
            add(idx, frozen, k, slow=rt)
            p += sps / FPS * rt
        # boundary hold: everybody has reached the end of subtask k
        add(idx, {r: True for r in ORDER}, k, n=int(sy["boundary_hold_s"] * FPS), boundary=True)
    add(idx, {r: True for r in ORDER}, n_sub - 1, n=int(sy["end_hold_s"] * FPS), boundary=True)
    return tl


def place_events(runs, tl):
    """absolute comparison-time window for every metadata event (first frame the run shows that step)"""
    evs = []
    for r in ORDER:
        run = runs[r]
        first_show = {}
        for t, fr in enumerate(tl):
            s = run.steps[fr["idx"][r]]["step"]
            first_show.setdefault(s, t)
        for e in run.meta["events"]:
            if e["step"] not in first_show:
                continue
            t0 = first_show[e["step"]] / FPS + e.get("offset_s", 0.0)
            evs.append({**e, "run": r, "t0": t0, "t1": t0 + e.get("duration_s", 2.5)})
    return sorted(evs, key=lambda e: e["t0"])


def auto_explanation(e, runs):
    if e.get("explanation"):
        return e["explanation"]
    name = runs[e["run"]].cfg["short"]
    if e["type"] == "premature_stop":
        return f"{name} predicts STOP — {e['detail'].lower()}. Its view is frozen until the other runs finish this subtask."
    if e["type"] == "subtask_completed":
        return f"{name} completes {e['title'].split(' completed')[0].lower()} ({e['detail']})."
    if e["type"] == "final_goal_reached":
        extra = " (illustration; not a measured model result)" if runs[e["run"]].cfg["kind"] == "conceptual" else ""
        return f"{name} reaches the final goal{extra}."
    return None


# ---------------------------------------------------------------- drawing
def static_background(runs):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((PX[0], 16), "StageVLN – Long-Horizon VLN Comparison", font=F(32, True), fill=FG)
    ep = CFG["episode"]
    d.text((PX[0] + 2, 58), f"SAME EPISODE  •  SAME START  •  {ep['scene'].upper()}  •  {ep['simulator'].upper()}",
           font=F(16, True), fill=MUTED)
    for i, r in enumerate(ORDER):
        c = runs[r].cfg; x = PX[i]; col = tuple(c["color"])
        d.rectangle([x, Y_TITLE, x + PW, Y_TITLE + H_TITLE], fill=PANEL)
        d.rectangle([x, Y_TITLE, x + PW, Y_TITLE + 4], fill=col)
        d.text((x + 14, Y_TITLE + 9), c["title"], font=F(21, True), fill=col)
        d.text((x + 14, Y_TITLE + 35), c["subtitle"], font=F(15), fill=MUTED)
        if c["kind"] == "conceptual":
            tag = "ILLUSTRATIVE – NOT A MEASURED RESULT"
            tw = text_w(d, tag, F(11, True))
            d.rounded_rectangle([x + 12, Y_TITLE + 54, x + tw + 26, Y_TITLE + 70], 4, outline=AMBER, width=1)
            d.text((x + 19, Y_TITLE + 56), tag, font=F(11, True), fill=AMBER)
        d.rectangle([x, Y_BAND, x + PW, Y_BAND + H_BAND], fill=PANEL)
        d.rectangle([x, Y_MAP, x + PW, Y_MAP + H_MAP], fill=PANEL)
    d.line([PX[0], Y_BOTTOM, PX[2] + PW, Y_BOTTOM], fill=FAINT, width=1)
    d.text((PX[0], Y_BOTTOM + 8), "INSTRUCTION", font=F(13, True), fill=MUTED)
    d.text((PX[0] + 110, Y_BOTTOM + 4), f"“{ep['instruction']}”", font=F(21), fill=FG)
    return img


def draw_band(d, x, run, active, frozen_status):
    """callout band: active callout if any, else a quiet status line"""
    col = tuple(run.cfg["color"])
    if active:
        e = active[-1]
        accent = RED if e["type"] in ("premature_stop",) else (AMBER if e["type"] in ("stop_candidate", "goal_not_verified") else
                                                                (GREEN if "reached" in e["type"] or "completed" in e["type"] else col))
        d.rectangle([x, Y_BAND, x + 6, Y_BAND + H_BAND], fill=accent)
        d.text((x + 20, Y_BAND + 10), fit_text(d, e["title"], F(23, True), PW - 30), font=F(23, True), fill=accent)
        if e.get("detail"):
            d.text((x + 20, Y_BAND + 44), fit_text(d, e["detail"], F(17), PW - 30), font=F(17), fill=FG)
    else:
        t, c = frozen_status
        d.ellipse([x + 20, Y_BAND + 33, x + 30, Y_BAND + 43], fill=c)
        d.text((x + 40, Y_BAND + 27), t, font=F(18), fill=c if c != MUTED else MUTED)


STATUS_TXT = {"start": ("Ready", MUTED), "navigating": ("Navigating", FG), "recovering": ("Recovering", (170, 185, 255)),
              "goal_reached": ("Goal reached", GREEN), "final_goal_reached": ("Final goal reached", GREEN),
              "premature_stop": ("Premature STOP", RED)}


def draw_info(d, x, run, i):
    s = run.steps[i]
    xi = x + 420
    rows = [("Step", f"{s['step']}"), ("Subtask", f"{s['subtask']}/{run.n_sub}"),
            ("Dist. to goal", "—" if s["distance_to_goal"] is None else f"{s['distance_to_goal']:.1f} m")]
    for j, (k, v) in enumerate(rows):
        d.text((xi, Y_MAP + 12 + j * 36), k, font=F(13), fill=MUTED)
        d.text((xi, Y_MAP + 27 + j * 36), v, font=F(18, True), fill=FG)
    t, c = STATUS_TXT.get(s["status"], (s["status"], FG))
    d.text((xi, Y_MAP + 12 + 3 * 36), "Status", font=F(13), fill=MUTED)
    d.text((xi, Y_MAP + 27 + 3 * 36), fit_text(d, t, F(16, True), PW - 426), font=F(16, True), fill=c)


def draw_progress(d, x, run, i):
    marks = run.subtask_marks(i)
    sym = {"done_ok": ("✓", GREEN), "done_fail": ("✗", RED), "active": ("→", FG), "todo": ("○", FAINT)}
    cx = x + 2
    for k, m in enumerate(marks):
        s, c = sym[m]
        label = f"{s} {k + 1} {run.sub[k]['target']}"
        f = F(16, m == "active")
        d.text((cx, Y_PROG + 4), label, font=f, fill=c if m != "todo" else MUTED)
        cx += text_w(d, label, f) + 26


def frozen_overlay(img, x, run, i, k):
    """overlay on a frozen (stopped) camera view"""
    reg = img.crop((x, Y_CAM, x + CAM_W, Y_CAM + CAM_H))
    st = run.sub[k] if k < len(run.sub) else None
    s = run.steps[i]
    d = ImageDraw.Draw(img)
    if s["status"] == "premature_stop":
        img.paste(Image.blend(reg, Image.new("RGB", reg.size, (0, 0, 0)), 0.70), (x, Y_CAM))
        lines = [("STOP predicted", F(34, True), RED), ("Goal NOT reached", F(26, True), FG),
                 (f"Subtask {s['subtask']} incomplete", F(22), FG)]
        y = Y_CAM + CAM_H // 2 - 70
        for t, f, c in lines:
            d.text((x + (CAM_W - text_w(d, t, f)) / 2, y), t, font=f, fill=c); y += 50
    else:
        img.paste(Image.blend(reg, Image.new("RGB", reg.size, (0, 0, 0)), 0.30), (x, Y_CAM))
        t = (f"Subtask {s['subtask']} completed ✓" if s["status"] in ("goal_reached", "final_goal_reached")
             else "Waiting") + "  ·  waiting for the other runs"
        if s["status"] == "final_goal_reached":
            t = "Final goal reached ✓"
        d.rectangle([x, Y_CAM, x + CAM_W, Y_CAM + 36], fill=(0, 0, 0))
        d.text((x + 12, Y_CAM + 8), t, font=F(17, True), fill=GREEN if "✓" in t else FG)


def draw_bottom(d, fr, runs, explanation, evs, total_t, t):
    ep = CFG["episode"]
    k = fr["seg"]
    y = Y_BOTTOM + 40
    d.text((PX[0], y + 4), "SUBTASKS", font=F(13, True), fill=MUTED)
    cx = PX[0] + 110
    for j, s in enumerate(ep["subtasks"]):
        label = f"[{j + 1}] {s}"
        if j == k:
            tw = text_w(d, label, F(18, True))
            d.rounded_rectangle([cx - 8, y - 3, cx + tw + 8, y + 26], 5, outline=FG, width=2)
            d.text((cx, y), label, font=F(18, True), fill=FG)
            cx += tw + 34
        else:
            d.text((cx, y), label, font=F(18), fill=MUTED)
            cx += text_w(d, label, F(18)) + 34
    note = "aligned at subtask boundaries"
    if fr["slow"] < 1:
        note = f"slow motion {fr['slow']:.2f}×  ·  " + note
    d.text((PX[2] + PW - text_w(d, note, F(14)), y + 4), note, font=F(14), fill=AMBER if fr["slow"] < 1 else MUTED)
    y += 40
    d.text((PX[0], y + 3), "EVENT", font=F(13, True), fill=MUTED)
    d.text((PX[0] + 110, y), fit_text(d, explanation, F(18), PX[2] + PW - PX[0] - 110), font=F(18), fill=FG)
    if CFG.get("show_timeline", True):
        y += 38
        x0, x1 = PX[0] + 110, PX[2] + PW
        d.text((PX[0], y - 5), "TIMELINE", font=F(13, True), fill=MUTED)
        d.rectangle([x0, y, x1, y + 6], fill=PANEL2)
        d.rectangle([x0, y, x0 + (x1 - x0) * t / total_t, y + 6], fill=FAINT)
        for e in evs:
            if not e.get("timeline_label"):
                continue
            xe = x0 + (x1 - x0) * e["t0"] / total_t
            d.rectangle([xe - 2, y - 5, xe + 2, y + 11], fill=tuple(runs[e["run"]].cfg["color"]))
        xp = x0 + (x1 - x0) * t / total_t
        d.ellipse([xp - 6, y - 3, xp + 6, y + 9], fill=FG)


def card(lines, footer=None):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    items, y = [], 0
    for t, size, bold, col in lines:
        for ln in (wrap(d, t, F(size, bold), 1500) if t else [""]):
            items.append((ln, size, bold, col, y)); y += int(size * 1.4)
        y += 10
    y0 = (H - y) / 2
    for ln, size, bold, col, yy in items:
        d.text(((W - text_w(d, ln, F(size, bold))) / 2, y0 + yy), ln, font=F(size, bold), fill=col)
    if footer:
        d.text(((W - text_w(d, footer, F(18))) / 2, H - 70), footer, font=F(18), fill=MUTED)
    return img


def end_screen(runs):
    img = card([], footer=CFG["footer"])
    d = ImageDraw.Draw(img)
    d.text(((W - text_w(d, "Summary", F(40, True))) / 2, 280), "Summary", font=F(40, True), fill=FG)
    d.text(((W - text_w(d, "Same episode, same start • outcomes as recorded by the simulator", F(18))) / 2, 336),
           "Same episode, same start • outcomes as recorded by the simulator", font=F(18), fill=MUTED)
    for i, r in enumerate(ORDER):
        run = runs[r]; x = PX[i]; col = tuple(run.cfg["color"])
        n_ok = sum(s["completed"] for s in run.sub)
        d.rectangle([x, 410, x + PW, 414], fill=col)
        d.text((x, 432), run.cfg["title"], font=F(24, True), fill=col)
        lines = []
        if run.cfg["kind"] == "reference":
            lines = [("✓", f"{n_ok}/{run.n_sub} subtasks completed", GREEN)]
        elif run.cfg["kind"] == "measured":
            first_fail = next((s for s in run.sub if not s["completed"]), None)
            if first_fail:
                lines.append(("✗", f"Premature STOP during Subtask {first_fail['subtask']}", RED))
                lines.append(("", f"STOP {first_fail['stop_distance_m']:.1f} m from the {first_fail['target']}", MUTED))
            lines.append(("✗" if n_ok < run.n_sub else "✓", f"{n_ok}/{run.n_sub} subtasks completed",
                          RED if n_ok < run.n_sub else GREEN))
        else:
            kinds = {e["type"] for e in run.meta["events"]}
            if "goal_not_verified" in kinds or "stop_candidate" in kinds:
                lines.append(("✓", "Premature STOP rejected", GREEN))
            if "recovery_initiated" in kinds:
                lines.append(("✓", "Navigation resumed", GREEN))
            lines.append(("✓" if n_ok == run.n_sub else "✗", f"{n_ok}/{run.n_sub} subtasks reached in the illustration", GREEN if n_ok == run.n_sub else RED))
            lines.append(("", "Conceptual demonstration – recovery path from a", AMBER))
            lines.append(("", "scripted planner; not a measured model result", AMBER))
        y = 486
        for sym, t, c in lines:
            if sym:
                d.text((x, y), sym, font=F(24, True), fill=c)
            d.text((x + 34, y + 2), t, font=F(21, sym != ""), fill=c if sym else c)
            y += 42
    return img


def fade(img, a):
    return img if a >= 1 else Image.blend(Image.new("RGB", img.size, BG), img, max(a, 0))


# ---------------------------------------------------------------- main
def main():
    t_start = time.time()
    runs = {r: Run(r) for r in ORDER}
    print("Source videos:")
    for r in ORDER:
        p = probe(runs[r].video)
        print(f"  {os.path.basename(runs[r].video):42s} {p['width']}x{p['height']}  {p['fps']:.2f} fps  "
              f"{p['duration_s']:.2f} s  {p['frames']} frames")
        last = max(s["frame"] for s in runs[r].steps)
        if last >= p["frames"]:
            sys.exit(f"metadata frame {last} beyond end of {runs[r].video}")
    mb = CFG["source_layout"]["map_box"]
    sc = min((PW - 196) / mb[2], (H_MAP - 4) / mb[3])            # uniform scale: never distorted
    map_size = (int(mb[2] * sc), int(mb[3] * sc))
    print("Decoding cropped regions ...")
    for r in ORDER:
        runs[r].load_frames(map_size)

    tl = build_timeline(runs)
    evs = place_events(runs, tl)
    total_t = len(tl) / FPS
    bg = static_background(runs)

    out = os.path.join(HERE, CFG["output"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium",
                            "-crf", str(CFG["crf"]), "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
                           stdin=subprocess.PIPE)
    n_written = 0

    def emit(img):
        nonlocal n_written
        enc.stdin.write(img.tobytes()); n_written += 1

    # ---- intro
    ep = CFG["episode"]
    intro = card([("StageVLN", 72, True, FG), ("Long-Horizon Vision-Language Navigation", 32, False, FG), ("", 10, False, FG),
                  ("Ground Truth  vs  FantasyVLN  vs  StageVLN Recovery", 28, True, MUTED),
                  (f"{ep['scene'].replace('HM3D', 'HM3D Scene')}  •  {ep['simulator']}", 24, False, MUTED), ("", 10, False, FG),
                  ("Right panel: conceptual recovery – illustrative, not a measured model result", 20, False, AMBER)],
                 footer=CFG["footer"])
    instr = card([("INSTRUCTION", 20, True, MUTED), (f"“{ep['instruction']}”", 36, False, FG), ("", 16, False, FG)] +
                 [(f"[{j + 1}]  {s}", 26, False, FG) for j, s in enumerate(ep["subtasks"])] +
                 [("", 14, False, FG), ("Three sequential subtasks • same episode and start position for all runs", 20, False, MUTED)])
    for im, dur in ((intro, CFG["intro"]["title_s"]), (instr, CFG["intro"]["instruction_s"])):
        n = int(dur * FPS); fd = int(0.4 * FPS)
        for f in range(n):
            emit(fade(im, min(1, (f + 1) / fd, (n - f) / fd)))

    # ---- comparison
    explanation = "All three runs start from the same position. Subtask 1: " + ep["subtasks"][0].lower() + "."
    last_seg = 0
    for t_i, fr in enumerate(tl):
        t = t_i / FPS
        if fr["seg"] != last_seg:
            last_seg = fr["seg"]
            failed_prev = [runs[r].cfg["short"] for r in ORDER
                           if not runs[r].sub[last_seg - 1]["completed"]]
            explanation = f"Subtask {last_seg + 1}: {ep['subtasks'][last_seg].lower()}."
            if failed_prev:
                explanation += (f" Benchmark protocol: {', '.join(failed_prev)} continues from where it stopped; "
                                f"its subtask {last_seg} counts as failed.")
        for e in evs:
            if e["t0"] <= t < e["t0"] + 1.0 / FPS:
                ex = auto_explanation(e, runs)
                if ex:
                    explanation = ex
        img = bg.copy()
        d = ImageDraw.Draw(img)
        for i, r in enumerate(ORDER):
            run, x = runs[r], PX[i]
            si = fr["idx"][r]
            s = run.steps[si]
            img.paste(run.cam[s["frame"]], (x, Y_CAM))
            img.paste(run.map[s["frame"]], (x + 4, Y_MAP + (H_MAP - map_size[1]) // 2))
            if fr["frozen"][r] and s["step"] > 0 and s["action"] == "stop":
                frozen_overlay(img, x, run, si, fr["seg"])
            active = [e for e in evs if e["run"] == r and e["t0"] <= t < e["t1"]]
            st = STATUS_TXT.get(s["status"], (s["status"], FG))
            if fr["frozen"][r] and s["action"] == "stop":
                st = (st[0] + " · frozen", st[1])
            draw_band(d, x, run, active, st)
            draw_info(d, x, run, si)
            draw_progress(d, x, run, si)
        draw_bottom(d, fr, runs, explanation, evs, total_t, t)
        emit(img)
        if t_i % (len(tl) // 20 or 1) == 0:
            print(f"  comparison {100 * t_i / len(tl):5.1f}%  ({t_i}/{len(tl)} frames, {time.time() - t_start:.0f} s)", flush=True)

    # ---- end screen
    es = end_screen(runs)
    n = int(CFG["end_screen_s"] * FPS); fd = int(0.5 * FPS)
    for f in range(n):
        emit(fade(es, min(1, (f + 1) / fd, (n - f) / fd)))
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit("ffmpeg encoding failed")
    print(f"Wrote {os.path.relpath(out, HERE)}: {n_written} frames, {n_written / FPS:.1f} s at {FPS} fps "
          f"({time.time() - t_start:.0f} s)")
    json.dump([{k: e[k] for k in ("run", "type", "title", "step", "t0", "t1")} for e in evs],
              open(os.path.join(HERE, "output", "event_schedule.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

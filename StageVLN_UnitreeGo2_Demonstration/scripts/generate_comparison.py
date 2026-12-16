#!/usr/bin/env python
"""Render the four demonstration videos (1920x1080, H.264) from the recorded simulator frames.

  01_GroundTruth_Reference_Navigation.mp4   dataset expert actions replayed in Habitat (verified)
  02_FantasyVLN_Baseline.mp4                real FantasyVLN inference run (measured)
  03_StageVLN_Conceptual_Recovery.mp4       scripted illustration (NOT a model result)
  04_StageVLN_Three_Way_Comparison.mp4      the three, aligned at shared events (documentation/sync_plan.json)

Every frame shows a real simulator observation from the corresponding run; overlays only add labels.
Outcome labels are read from each run's simulator results (episode.json), never typed in by hand.

  python scripts/synchronize_videos.py && python scripts/generate_comparison.py
Needs Pillow + numpy (fantasyvln_eval env) and the system ffmpeg.
"""
import functools, json, os, subprocess, textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJ, "videos", "source")
W, H, FPS = 1920, 1080, 8
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BG, FG, MUTED, PANEL = (17, 20, 24), (236, 238, 241), (150, 156, 165), (30, 34, 40)
RED, GREEN, AMBER = (220, 72, 72), (60, 170, 100), (232, 160, 50)

RUNS = {
    "gt": dict(dir="ground_truth_replay__batch_1__episode_20", color=(60, 170, 100),
               title="Ground Truth / Reference Trajectory", short="GROUND TRUTH / REFERENCE",
               sub="LH-VLN dataset expert actions, replayed in Habitat (verified)",
               out="processed/01_GroundTruth_Reference_Navigation.mp4"),
    "baseline": dict(dir="fantasyvln_baseline__batch_1__episode_20", color=(230, 126, 60),
                     title="FantasyVLN Baseline", short="FANTASYVLN BASELINE",
                     sub="Real inference with the official pretrained checkpoint (measured)",
                     out="processed/02_FantasyVLN_Baseline.mp4"),
    "stagevln": dict(dir="stagevln_conceptual_recovery__batch_1__episode_20", color=(110, 130, 250),
                     title="StageVLN — Conceptual Recovery Demonstration", short="STAGEVLN · CONCEPTUAL RECOVERY",
                     sub="Illustrative behavior; not a measured model result.",
                     out="processed/03_StageVLN_Conceptual_Recovery.mp4"),
}


@functools.lru_cache(maxsize=None)
def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def wrap(draw, text, fnt, width):
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if draw.textlength(t, font=fnt) <= width:
            cur = t
        else:
            lines.append(cur); cur = w_
    if cur:
        lines.append(cur)
    return lines


# ----------------------------------------------------------------------------- data
class Run:
    def __init__(self, key):
        self.key, self.cfg = key, RUNS[key]
        self.dir = os.path.join(SRC, self.cfg["dir"])
        self.steps = [json.loads(l) for l in open(os.path.join(self.dir, "steps.jsonl"))]
        self.meta = json.load(open(os.path.join(self.dir, "episode.json")))
        self.res = self.meta["result"]
        self.n = len(self.meta["targets"])
        self.stop_idx = [i for i, s in enumerate(self.steps) if s["predicted_action"] == "stop"]

    def frame_path(self, idx, view="front"):        # idx = step index; -1 = initial observation
        return os.path.join(self.dir, "frames", f"{idx + 1:04d}_{view}.png")

    @functools.lru_cache(maxsize=64)
    def view(self, idx, view, size):
        return Image.open(self.frame_path(idx, view)).convert("RGB").resize((size, size), Image.LANCZOS)

    def pose(self, idx):
        if idx < 0:
            return self.steps[0]["position_before"], self.steps[0]["yaw_before_deg"]
        return self.steps[idx]["position_after"], self.steps[idx]["yaw_after_deg"]

    def stage_at(self, idx):
        return 0 if idx < 0 else self.steps[idx]["stage"]

    def subtask_status(self, idx):
        """per stage: ('done', ok, err) | ('active',) | ('pending',) after step idx"""
        out, ended = [], [i for i in self.stop_idx if i <= idx]
        for k in range(self.n):
            if k < len(ended):
                out.append(("done", bool(self.res["successes"][k]), float(self.res["navigation_errors"][k])))
            elif k == len(ended) and not (idx >= 0 and self.steps[idx]["episode_over"]):
                out.append(("active",))
            else:
                out.append(("pending",))
        return out

    def dist(self, idx):
        if idx < 0:
            return None
        s = self.steps[idx]
        if s["predicted_action"] == "stop":
            return float(self.res["navigation_errors"][s["stage"]])
        return float(s["geodesic_distance_after_m"])


# ----------------------------------------------------------------------------- top-down maps (2 floors)
class FloorMaps:
    """Two-floor top-down map from navmesh points sampled in the same scene (y-up; floors split at y=-0.2)."""
    SPLIT = -0.2

    def __init__(self, nav_pts, goals, w, h):
        self.w, self.h = w, h                       # size of ONE floor map
        p = np.array(nav_pts)
        self.x0, self.x1 = p[:, 0].min() - 0.6, p[:, 0].max() + 0.6
        self.z0, self.z1 = p[:, 2].min() - 0.6, p[:, 2].max() + 0.6
        self.s = min((w - 8) / (self.x1 - self.x0), (h - 26) / (self.z1 - self.z0))
        self.ox = (w - (self.x1 - self.x0) * self.s) / 2
        self.oz = 22 + (h - 22 - (self.z1 - self.z0) * self.s) / 2
        self.goals = goals
        self.bg = []
        for fl in (0, 1):
            im = Image.new("RGB", (w, h), PANEL)
            d = ImageDraw.Draw(im)
            d.text((6, 3), "Ground floor" if fl == 0 else "Upper floor", font=font(15, True), fill=MUTED)
            for q in p[(p[:, 1] >= self.SPLIT) == bool(fl)]:
                u, v = self.uv(q)
                d.rectangle([u - 2, v - 2, u + 2, v + 2], fill=(70, 76, 86))
            for k, g in enumerate(goals):
                if (g[1] >= self.SPLIT) == bool(fl):
                    u, v = self.uv(g)
                    d.regular_polygon((u, v, 9), 5, fill=(250, 210, 70), outline=(40, 40, 40))
                    d.text((u + 9, v - 20), str(k + 1), font=font(15, True), fill=(250, 210, 70))
            self.bg.append(im)

    def uv(self, q):
        return self.ox + (q[0] - self.x0) * self.s, self.oz + (q[2] - self.z0) * self.s

    def floor(self, y):
        return 1 if y >= self.SPLIT else 0

    def render(self, run, idx, color):
        ims = [b.copy() for b in self.bg]
        ds = [ImageDraw.Draw(i) for i in ims]
        pts = [run.pose(-1)[0]] + [run.steps[i]["position_after"] for i in range(0, idx + 1)]
        for a, b in zip(pts[:-1], pts[1:]):
            fa, fb = self.floor(a[1]), self.floor(b[1])
            if fa == fb:
                ds[fa].line([self.uv(a), self.uv(b)], fill=color, width=3)
        for i in run.stop_idx:
            if i <= idx:
                q = run.steps[i]["position_after"]; u, v = self.uv(q); d = ds[self.floor(q[1])]
                col = GREEN if run.res["successes"][run.steps[i]["stage"]] else RED   # STOP that reached / missed its goal
                d.line([u - 6, v - 6, u + 6, v + 6], fill=col, width=3); d.line([u - 6, v + 6, u + 6, v - 6], fill=col, width=3)
        st = run.pose(-1)[0]; u, v = self.uv(st)
        ds[self.floor(st[1])].ellipse([u - 5, v - 5, u + 5, v + 5], outline=FG, width=2)
        pos, yaw = run.pose(idx); u, v = self.uv(pos); d = ds[self.floor(pos[1])]
        th = np.radians(yaw)
        d.line([u, v, u - 16 * np.sin(th), v - 16 * np.cos(th)], fill=FG, width=3)
        d.ellipse([u - 7, v - 7, u + 7, v + 7], fill=color, outline=FG, width=2)
        return ims


# ----------------------------------------------------------------------------- drawing helpers
def banner(img, box, text, color, sub=None, size=30):
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=color + (235,))
    f = font(size, True)
    tw = d.textlength(text, font=f)
    ty = y0 + (y1 - y0 - (size + (24 if sub else 0))) / 2 - 4
    d.text(((x0 + x1 - tw) / 2, ty), text, font=f, fill=(255, 255, 255))
    if sub:
        fs = font(19)
        sw = d.textlength(sub, font=fs)
        d.text(((x0 + x1 - sw) / 2, ty + size + 6), sub, font=fs, fill=(255, 255, 255))


def dim(img, box, a=0.45):
    reg = img.crop(box)
    img.paste(Image.blend(reg, Image.new("RGB", reg.size, (0, 0, 0)), a), box[:2])


def status_lines(run, idx):
    lines = []
    for k, st in enumerate(run.subtask_status(idx)):
        tgt = run.meta["targets"][k]
        if st[0] == "done":
            lines.append(((f"✓ {k + 1}. {tgt}  — reached ({st[2]:.2f} m)") if st[1]
                          else (f"✗ {k + 1}. {tgt}  — STOP at {st[2]:.1f} m, not reached"), GREEN if st[1] else RED))
        elif st[0] == "active":
            lines.append((f"▶ {k + 1}. {tgt}  — in progress", FG))
        else:
            lines.append((f"○ {k + 1}. {tgt}", MUTED))
    return lines


def action_text(run, idx):
    if idx < 0:
        return "start"
    return run.steps[idx]["predicted_action"].replace("_", " ")


class Encoder:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path, self.n = path, 0
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                                   "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                                  stdin=subprocess.PIPE)

    def add(self, img, times=1):
        b = img.tobytes()
        for _ in range(times):
            self.p.stdin.write(b); self.n += 1

    def close(self):
        self.p.stdin.close(); assert self.p.wait() == 0, f"ffmpeg failed for {self.path}"
        print(f"  wrote {os.path.relpath(self.path, PROJ)}  ({self.n} frames, {self.n / FPS:.1f} s)")


def card(lines):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    items, y = [], 0
    for text, size, bold, color in lines:
        for ln in (wrap(d, text, font(size, bold), 1500) if text else [""]):
            items.append((ln, size, bold, color, y))
            y += int(size * 1.35)
        y += 14
    y0 = (H - y) / 2                                   # centre the block vertically
    for ln, size, bold, color, yy in items:
        tw = d.textlength(ln, font=font(size, bold))
        d.text(((W - tw) / 2, y0 + yy), ln, font=font(size, bold), fill=color)
    return img


def outcome(run):
    k = sum(map(bool, run.res["successes"]))
    errs = " / ".join(f"{e:.2f}" for e in run.res["navigation_errors"])
    return k, errs


EPISODE_LINE = "Habitat-Sim 0.3.1 · HM3D scene 00861-GLAQ4DNUx5U · LH-VLN test episode batch_1/episode_20"


# ----------------------------------------------------------------------------- single-run videos
def render_single(run, maps, extra_events):
    c = run.cfg
    enc = Encoder(os.path.join(PROJ, "videos", c["out"]))
    instr = run.meta["instruction"]
    is_concept = run.key == "stagevln"
    intro = [(c["title"], 46, True, c["color"]), (EPISODE_LINE, 22, False, MUTED), ("", 10, False, FG),
             (f"Instruction: “{instr}”", 28, False, FG), ("", 10, False, FG), (c["sub"], 24, False, MUTED)]
    if is_concept:
        intro += [("The first 46 actions are the recorded FantasyVLN baseline actions. Where the baseline predicted "
                   "STOP too early, the STOP is withheld and the simulator's shortest-path planner (which knows the goal "
                   "location) drives the rest. It stands in for the proposed memory-guided recovery.", 22, False, AMBER)]
    enc.add(card(intro), FPS * 4)

    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    d.rectangle([0, 0, 14, 118], fill=c["color"])
    d.text((36, 18), c["title"], font=font(40, True), fill=c["color"])
    if is_concept:
        d.text((38, 72), c["sub"], font=font(24, True), fill=AMBER)
        d.text((38 + d.textlength(c["sub"], font=font(24, True)) + 30, 76), EPISODE_LINE, font=font(19), fill=MUTED)
    else:
        d.text((38, 74), c["sub"] + "   ·   " + EPISODE_LINE, font=font(20), fill=MUTED)
    for j, name in enumerate(("left camera", "front camera", "right camera")):
        d.text((30 + j * 630, 132), name, font=font(17), fill=MUTED)
    d.text((30, 770), "Instruction", font=font(18, True), fill=MUTED)
    y = 796
    for ln in wrap(d, instr, font(24), 1180):
        d.text((30, y), ln, font=font(24), fill=FG); y += 32
    d.text((30, 880), "Subtasks", font=font(18, True), fill=MUTED)

    recovery_from = run.meta.get("failure_point", {}).get("step_index")
    banner_until, banner_args = -1, None
    for idx in range(-1, len(run.steps)):
        img = base.copy()
        d = ImageDraw.Draw(img)
        for j, v in enumerate(("left", "front", "right")):
            img.paste(run.view(idx, v, 600), (30 + j * 630, 156))
        lines = status_lines(run, idx)
        for k, (t, col) in enumerate(lines):
            d.text((30, 906 + k * 32), t, font=font(22), fill=col)
        dist = run.dist(idx)
        info = f"step {max(idx + 1, 0):3d}   ·   action: {action_text(run, idx)}" + (f"   ·   {dist:.1f} m to current goal" if dist is not None and run.steps[idx]['predicted_action'] != 'stop' else "")
        d.text((640, 880), info, font=font(20), fill=FG)
        if is_concept and recovery_from is not None:
            if idx >= recovery_from:
                d.rounded_rectangle([1290, 770, 1890, 800], 6, fill=(40, 50, 100))
                d.text((1300, 773), "Memory-guided recovery (proposed) — scripted planner", font=font(18, True), fill=(190, 200, 255))
            else:
                d.rounded_rectangle([1290, 770, 1890, 800], 6, fill=(60, 45, 30))
                d.text((1300, 773), "Following the recorded FantasyVLN baseline actions", font=font(18, True), fill=(250, 200, 140))
        m0, m1 = maps.render(run, idx, c["color"])
        img.paste(m0, (1290, 808)); img.paste(m1, (1590, 808))
        hold = 1
        if idx in run.stop_idx:
            k = run.steps[idx]["stage"]; ok = run.res["successes"][k]; e = run.res["navigation_errors"][k]
            tgt = run.meta["targets"][k]
            if ok:
                banner_args = (f"STOP — {tgt} reached ({e:.2f} m from goal)", GREEN if not is_concept else (80, 100, 220), None)
            else:
                banner_args = (f"STOP predicted — {tgt} NOT reached ({e:.1f} m away)", RED, "Subtask failed (success requires STOP within 1 m)")
            banner_until, hold = idx + 6, FPS * 2
        if idx in extra_events:
            banner_args, hold = extra_events[idx], FPS * 3
            banner_until = idx + 6
        if idx <= banner_until and banner_args:
            banner(img, (30, 600, 1890, 700), *banner_args)
        enc.add(img, hold)

    k, errs = outcome(run)
    if run.key == "baseline":
        head, col = ("Destination Not Reached" if k < run.n else "All subtasks reached"), (RED if k < run.n else GREEN)
    elif run.key == "gt":
        head, col = f"Reference completed: {k}/{run.n} subtasks reached", GREEN
    else:
        head, col = f"Illustration: {k}/{run.n} subtasks reached with scripted recovery", c["color"]
    outro = [(head, 46, True, col),
             (f"{k}/{run.n} subtasks reached · STOP distance to each goal: {errs} m · {len(run.steps)} actions", 26, False, FG),
             ("Measured by the LH-VLN simulator (success = STOP within 1 m of the goal)", 22, False, MUTED)]
    if is_concept:
        outro += [("", 8, False, FG), ("Illustrative behavior; not a measured model result. StageVLN is under development; "
                                       "the recovery part used privileged goal information.", 24, True, AMBER)]
    enc.add(card(outro), FPS * 4)
    enc.close()


# ----------------------------------------------------------------------------- three-way comparison
def render_comparison(runs, maps_small, plan):
    enc = Encoder(os.path.join(PROJ, "videos", "comparison", "04_StageVLN_Three_Way_Comparison.mp4"))
    order = ["gt", "baseline", "stagevln"]
    instr = plan["instruction"]
    PW, VX = 620, [15 + j * (620 + 15) for j in range(3)]
    intro = [("StageVLN — Three-Way Navigation Comparison", 46, True, FG), (EPISODE_LINE, 22, False, MUTED),
             ("", 8, False, FG), (f"Instruction: “{instr}”", 28, False, FG), ("", 8, False, FG),
             ("Left: dataset reference trajectory (verified)   ·   Middle: FantasyVLN baseline (real inference)", 24, False, FG),
             ("Right: StageVLN conceptual recovery — illustrative behavior; not a measured model result", 24, True, AMBER),
             ("", 8, False, FG),
             ("Same scene, instruction and start pose. Panels are aligned at subtask boundaries; a panel that finishes a "
              "subtask early waits for the others.", 21, False, MUTED)]
    enc.add(card(intro), FPS * 5)

    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    d.text((20, 14), "Long-horizon VLN in Habitat · same episode, same start · aligned at subtask boundaries",
           font=font(26, True), fill=FG)
    for j, r in enumerate(order):
        c = runs[r].cfg; x = VX[j]
        d.rectangle([x, 62, x + PW, 122], fill=c["color"])
        d.text((x + 12, 66), c["short"], font=font(24, True), fill=(255, 255, 255))
        d.text((x + 12, 96), c["sub"] if r != "stagevln" else "Illustrative behavior; not a measured model result",
               font=font(16, r == "stagevln"), fill=(255, 255, 255))
        if r == "stagevln":
            for t in range(0, PW, 24):                 # dashed outline marks the conceptual panel
                d.line([x + t, 60, x + min(t + 12, PW), 60], fill=AMBER, width=3)
                d.line([x + t, 944, x + min(t + 12, PW), 944], fill=AMBER, width=3)
    d.rectangle([0, 950, W, H], fill=PANEL)
    d.text((20, 958), "Instruction", font=font(17, True), fill=MUTED)
    y = 980
    for ln in wrap(d, f"“{instr}”", font(25), 1880)[:2]:
        d.text((20, y), ln, font=font(25), fill=FG); y += 33
    subs = "   →   ".join(f"{k + 1}. {t}" for k, t in enumerate(plan["targets"]))
    d.text((20, 1046), "Subtasks:  " + subs, font=font(19), fill=MUTED)

    div = plan["divergence_event"]["step_index"]
    starts = {r: [rg[0] if rg else None for rg in plan["runs"][r]["stage_ranges"]] for r in order}

    def frame(idx_by_run, waiting, banners, stage_k, note):
        img = base.copy()
        d = ImageDraw.Draw(img)
        d.text((W - 20 - d.textlength(note, font=font(19)), 20), note, font=font(19), fill=MUTED)
        for j, r in enumerate(order):
            run, x, idx = runs[r], VX[j], idx_by_run[r]
            img.paste(run.view(idx, "front", 560), (x + 30, 128))
            if waiting.get(r):
                dim(img, (x + 30, 128, x + 590, 688), 0.5)
                d.text((x + 50, 140), waiting[r], font=font(20, True), fill=FG)
            dist = run.dist(idx)
            st = run.subtask_status(idx)
            done = sum(1 for s in st if s[0] == "done" and s[1])
            line = f"step {max(idx + 1, 0):3d} · {action_text(run, idx)}"
            line2 = f"subtasks reached: {done}/{run.n}" + (f" · {dist:.1f} m to goal" if dist is not None and run.steps[idx]["predicted_action"] != "stop" and not waiting.get(r) else "")
            d.text((x + 8, 694), line, font=font(19), fill=FG)
            d.text((x + 8, 718), line2, font=font(19), fill=FG)
            m0, m1 = maps_small.render(run, idx, run.cfg["color"])
            img.paste(m0, (x + 4, 746)); img.paste(m1, (x + 4 + 308, 746))
            if r in banners:
                t, col, sub = banners[r]
                banner(img, (x + 30, 560, x + 590, 680), t, col, sub, size=24)
        return img

    first = frame({r: -1 for r in order}, {}, {}, 0, "start (common initial state)")
    enc.add(first, FPS * 2)
    persist = {}
    for seg in plan["segments"]:
        k = seg["stage"]
        for f in range(seg["frames"]):
            idx, waiting, banners = {}, {}, {}
            for r in order:
                L, s0 = seg["actions"][r], starts[r][k]
                if L == 0:
                    idx[r] = runs[r].stop_idx[-1] if runs[r].stop_idx else len(runs[r].steps) - 1
                    waiting[r] = "episode over"
                    continue
                idx[r] = s0 + min(f, L - 1)
                if f >= L:
                    ok = runs[r].res["successes"][k]
                    waiting[r] = f"subtask {k + 1} ended — waiting" if ok else f"STOP at {runs[r].res['navigation_errors'][k]:.1f} m — subtask {k + 1} failed"
                if f == L - 1 and runs[r].steps[idx[r]]["predicted_action"] == "stop":
                    ok = runs[r].res["successes"][k]; e = runs[r].res["navigation_errors"][k]
                    persist[r] = (f + FPS * 2, k, ("Goal reached" if ok else "STOP predicted — not reached",
                                                   GREEN if ok else RED, f"{seg['target']}: {e:.2f} m from goal" if ok else f"{seg['target']}: {e:.1f} m away"))
            note = f"aligned on subtask {k + 1}/{len(plan['segments'])}: {seg['target']}"
            if k == plan["divergence_event"]["stage"] and f == div:
                # the shared event: baseline predicts STOP at this pose; the conceptual demo withholds it.
                # Both panels show the same state (after the last shared action, step index div-1).
                idx_h = dict(idx); idx_h["stagevln"] = div - 1
                hold_b = {r: a for r, (u, kk, a) in persist.items() if kk == k and f <= u}
                hold_b["baseline"] = ("STOP predicted — not reached", RED, f"{plan['targets'][k]}: {plan['divergence_event']['baseline_stop_distance_m']:.1f} m away")
                hold_b["stagevln"] = ("Goal not verified — Continue navigation", AMBER, "Memory-guided recovery (proposed)")
                enc.add(frame(idx_h, waiting, hold_b, k, "event: baseline premature STOP (same pose)"), FPS * 4)
                persist["stagevln"] = (f + FPS * 3, k, ("Memory-guided recovery (proposed)", (80, 100, 220), "scripted planner — illustrative"))
            for r, (until, kk, args) in list(persist.items()):
                if kk == k and f <= until:
                    banners[r] = args
            enc.add(frame(idx, waiting, banners, k, note))
    # outro: outcomes
    last = {r: len(runs[r].steps) - 1 for r in order}
    ban = {}
    for r in order:
        k_, errs = outcome(runs[r])
        if r == "gt":
            ban[r] = (f"Reference: {k_}/{runs[r].n} reached", GREEN, f"stop errors {errs} m")
        elif r == "baseline":
            ban[r] = ("Destination Not Reached" if k_ < runs[r].n else f"{k_}/{runs[r].n} reached", RED if k_ < runs[r].n else GREEN,
                      f"{k_}/{runs[r].n} reached · stop errors {errs} m")
        else:
            ban[r] = (f"Illustration: {k_}/{runs[r].n} reached", (80, 100, 220), "not a measured model result")
    enc.add(frame(last, {}, ban, 2, "final outcome (simulator-measured; right panel is illustrative)"), FPS * 5)
    enc.close()
    return frame


def main():
    plan = json.load(open(os.path.join(PROJ, "documentation", "sync_plan.json")))
    runs = {k: Run(k) for k in RUNS}
    nav = runs["stagevln"].meta["navmesh_points"]
    gt = runs["gt"]
    goals = [gt.steps[i]["goal_coord_used"] for i in gt.stop_idx]      # goal instances the reference reached
    maps = FloorMaps(nav, goals, 296, 262)
    maps_small = FloorMaps(nav, goals, 304, 196)
    div = runs["stagevln"].meta["failure_point"]
    ev3 = {div["step_index"] - 1: ("Goal not verified — Continue navigation", AMBER,
                                   f"FantasyVLN predicted STOP here, {div['geodesic_distance_m']:.1f} m from the {div['target']}; "
                                   "the conceptual controller withholds it")}
    for k in ("gt", "baseline", "stagevln"):
        render_single(runs[k], maps, ev3 if k == "stagevln" else {})
    render_comparison(runs, maps_small, plan)


if __name__ == "__main__":
    main()

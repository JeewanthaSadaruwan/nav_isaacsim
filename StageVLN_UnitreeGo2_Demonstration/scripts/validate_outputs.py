#!/usr/bin/env python3
"""Final checks for the StageVLN / Unitree Go2 demonstration package.

  * the four required videos exist with the exact names, are 1920x1080 H.264 and decode without errors
  * the PDF exists, has exactly 2 pages, and lists its hyperlinks (each is fetched; the HTTP status is reported)
  * the three source runs share episode, instruction and start pose; labels match each run's metadata
  * documentation files and thumbnails exist
Exit code 0 only if every check passes.

  python3 scripts/validate_outputs.py [--no-network]
"""
import json, os, re, subprocess, sys, urllib.request, zlib

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEOS = {
    "videos/processed/01_GroundTruth_Reference_Navigation.mp4": "gt",
    "videos/processed/02_FantasyVLN_Baseline.mp4": "baseline",
    "videos/processed/03_StageVLN_Conceptual_Recovery.mp4": "stagevln",
    "videos/comparison/04_StageVLN_Three_Way_Comparison.mp4": "all",
}
PDF = "output/StageVLN_UnitreeGo2_Project_Overview.pdf"
DOCS = ["documentation/video_metadata.csv", "documentation/simulation_scenarios.md",
        "documentation/video_manifest.md", "documentation/sync_plan.json", "latex/main.tex",
        "latex/references.bib", "latex/figures/comparison_thumbnail.jpg", "README.md"]
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,width,height,r_frame_rate:format=duration", "-of", "json", p],
                       capture_output=True, text=True)
    j = json.loads(r.stdout)
    return j["streams"][0], float(j["format"]["duration"])


def pdf_links(path):
    raw = open(path, "rb").read()
    blobs = [raw]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        try:
            blobs.append(zlib.decompress(m.group(1)))
        except Exception:
            pass
    links = set()
    for b in blobs:
        links.update(x.decode("latin-1") for x in re.findall(rb"/URI\s*\((.*?)\)", b))
    return sorted(links)


def main():
    net = "--no-network" not in sys.argv
    for rel, _ in VIDEOS.items():
        p = os.path.join(PROJ, rel)
        if not os.path.exists(p):
            check(f"video exists: {rel}", False); continue
        s, dur = probe(p)
        check(f"video format: {os.path.basename(rel)}", s["codec_name"] == "h264" and s["width"] == 1920 and s["height"] == 1080,
              f"{s['codec_name']} {s['width']}x{s['height']} {s['r_frame_rate']} fps, {dur:.1f} s")
        err = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "null", "-"], capture_output=True, text=True).stderr
        check(f"video decodes cleanly: {os.path.basename(rel)}", not err.strip(), err.strip()[:200])

    pdf = os.path.join(PROJ, PDF)
    if os.path.exists(pdf):
        info = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        check("PDF has exactly 2 pages", pages == 2, f"{pages} pages")
        links = pdf_links(pdf)
        check("PDF contains hyperlinks", bool(links), f"{len(links)} unique")
        for u in links:
            if not net:
                print(f"       link (not fetched): {u}"); continue
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
                code = urllib.request.urlopen(req, timeout=20).status
            except Exception as e:
                code = getattr(e, "code", repr(e))
            check(f"link reachable: {u}", code == 200, f"HTTP {code}")
    else:
        check("PDF exists", False, PDF)

    plan = json.load(open(os.path.join(PROJ, "documentation", "sync_plan.json")))
    check("same start pose in all three runs", plan["same_start_pose"])
    check("same instruction in all three runs", plan["same_instruction"])
    src = os.path.join(PROJ, "videos", "source")
    modes = {}
    for d in os.listdir(src):
        ep = os.path.join(src, d, "episode.json")
        if os.path.exists(ep):
            e = json.load(open(ep))
            modes[d] = (e.get("mode", "fantasyvln_inference" if e.get("checkpoint") else "?"), e["result"]["successes"])
    for d, (m, s) in sorted(modes.items()):
        print(f"       source {d}: mode={m} successes={s}")
    gt = modes.get("ground_truth_replay__batch_1__episode_20")
    bl = modes.get("fantasyvln_baseline__batch_1__episode_20")
    st = modes.get("stagevln_conceptual_recovery__batch_1__episode_20")
    check("GT label backed by data (ground_truth_replay, all subtasks reached)", bool(gt) and gt[0] == "ground_truth_replay" and all(gt[1]))
    check("baseline 'Destination Not Reached' backed by simulator result", bool(bl) and bl[0] == "fantasyvln_inference" and not all(bl[1]))
    check("conceptual run is flagged as NOT a model result", bool(st) and "NOT a model result" in st[0])
    for rel in DOCS:
        check(f"file exists: {rel}", os.path.exists(os.path.join(PROJ, rel)))
    for rel in VIDEOS:
        t = os.path.join(PROJ, "videos", "thumbnails", os.path.basename(rel).replace(".mp4", ".png"))
        check(f"thumbnail exists: {os.path.basename(t)}", os.path.exists(t))
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

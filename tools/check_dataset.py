#!/usr/bin/env python
"""Integrity check for the FantasyVLN / LH-VLN online-evaluation data.

Checks
  * official directory layout under fantasy-vln/lhvln/data
  * episode_task schema (every field the evaluation code reads)
  * episode <-> task/ and step_task/ consistency
  * HM3D scene presence for every split (train / valid / test as built by run.py), incl. semantics
  * scene dataset config lists every required scene
Exit code 0 = no structural errors (missing HM3D scenes are reported, not treated as errors).
"""
import argparse
import collections
import gzip
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.path.expanduser("~/jeewan_space/nav_isaac_sim/fantasy-vln"))
ap.add_argument("--json", default=None, help="write the report as JSON here")
a = ap.parse_args()
D = os.path.join(a.repo, "lhvln/data")
errors, report = [], collections.OrderedDict()


def err(msg):
    errors.append(msg)
    print("ERROR", msg)


# 1. layout
for p in ["hm3d", "hm3d/hm3d_annotated_basis.scene_dataset_config.json", "task", "step_task", "episode_task"]:
    if not os.path.exists(os.path.join(D, p)):
        err(f"missing {p}")
for b in range(1, 9):
    for p in [f"task/batch_{b}", f"step_task/batch_{b}", f"episode_task/batch_{b}.json.gz"]:
        if not os.path.exists(os.path.join(D, p)):
            err(f"missing {p}")

# 2. schema + consistency
REQ_LH = {"Task instruction": str, "Subtask list": list, "Robot": str, "Scene": str, "Object": list,
          "Start pos": list, "gt_step": list}
REQ_ST = {"trajectory path": str, "start": int, "end": int, "Robot": str, "Scene": str, "target": list,
          "Region": list, "start_pos": list, "start_yaw": (int, float), "Task instruction": str}
episodes = []
for b in range(1, 9):
    f = os.path.join(D, f"episode_task/batch_{b}.json.gz")
    if not os.path.exists(f):
        continue
    data = json.load(gzip.open(f, "rt"))
    for k, v in data.items():
        lh = v.get("lh_task", {})
        for key, typ in REQ_LH.items():
            if not isinstance(lh.get(key), typ):
                err(f"batch_{b}/{k}: lh_task.{key} missing or not {typ}")
        moves = [t for t in lh.get("Subtask list", []) if "Move_to" in t]
        if len(moves) != len(lh.get("gt_step", [])):
            err(f"batch_{b}/{k}: {len(moves)} Move_to subtasks but {len(lh.get('gt_step', []))} gt_step entries")
        if lh.get("Robot") not in ("spot", "stretch"):
            err(f"batch_{b}/{k}: unknown robot {lh.get('Robot')}")
        for i, st in enumerate(v.get("st_task", [])):
            for key, typ in REQ_ST.items():
                if not isinstance(st.get(key), typ):
                    err(f"batch_{b}/{k}: st_task[{i}].{key} missing or wrong type")
        n = len(moves)
        tdir = os.path.join(D, "task", f"batch_{b}", str(n), lh.get("Task instruction", ""))
        if not os.path.isfile(os.path.join(tdir, "config.json")):
            err(f"batch_{b}/{k}: task config not found at task/batch_{b}/{n}/<instruction>/config.json")
        episodes.append((b, k, lh.get("Scene", "?"), n, len(v.get("st_task", []))))
report["episodes_total"] = len(episodes)
report["step_tasks_total"] = sum(e[4] for e in episodes)
report["stages_histogram"] = dict(collections.Counter(e[3] for e in episodes))
report["step_task_json_files"] = sum(len(os.listdir(os.path.join(D, "step_task", f"batch_{b}")))
                                     for b in range(1, 9) if os.path.isdir(os.path.join(D, "step_task", f"batch_{b}")))

# 3. scenes per split (same rule as utils.dataset.split_datasets_by_scene) + presence
cfg_path = os.path.join(D, "hm3d/hm3d_annotated_basis.scene_dataset_config.json")
cfg_globs = json.load(open(cfg_path))["stages"]["paths"][".glb"] if os.path.exists(cfg_path) else []


def split_of(scene):
    n = int(scene[:5])
    return "train" if n < 700 else ("valid" if n < 800 else "test")


def installed(scene):
    sub = "train" if int(scene[2]) < 8 else "val"        # habitat_base.config.make_setting
    sid = scene.split("-")[1]
    d = os.path.join(D, "hm3d", sub, scene)
    return {
        "dir": f"{sub}/{scene}",
        "basis_glb": os.path.exists(os.path.join(d, f"{sid}.basis.glb")),
        "navmesh": os.path.exists(os.path.join(d, f"{sid}.basis.navmesh")),
        "semantic_glb": os.path.exists(os.path.join(d, f"{sid}.semantic.glb")),
        "semantic_txt": os.path.exists(os.path.join(d, f"{sid}.semantic.txt")),
        "in_dataset_config": f"{sub}/{scene}/*.basis.glb" in cfg_globs,
    }


splits = collections.OrderedDict()
for name in ("train", "valid", "test"):
    eps = [e for e in episodes if split_of(e[2]) == name]
    scenes = sorted({e[2] for e in eps})
    st = {s: installed(s) for s in scenes}
    ready = [s for s in scenes if all(st[s][k] for k in ("basis_glb", "navmesh", "semantic_glb", "semantic_txt"))]
    partial = [s for s in scenes if st[s]["basis_glb"] and s not in ready]
    for s in scenes:
        if not st[s]["in_dataset_config"]:
            err(f"scene {s} not listed in hm3d_annotated_basis.scene_dataset_config.json")
    splits[name] = {"episodes": len(eps), "scenes": len(scenes),
                    "scenes_ready": len(ready), "episodes_ready": sum(1 for e in eps if e[2] in ready),
                    "scenes_partial": partial, "ready_scene_ids": ready,
                    "missing_scene_ids": [s for s in scenes if s not in ready]}
report["splits"] = splits

print(json.dumps({k: v for k, v in report.items() if k != "splits"}, indent=1))
for name, s in splits.items():
    print(f"{name:5s}: {s['episodes']:4d} episodes / {s['scenes']:3d} scenes | ready: {s['episodes_ready']:4d} episodes, "
          f"{s['scenes_ready']:3d} scenes | partial: {s['scenes_partial']}")
print("test scenes missing:", " ".join(splits["test"]["missing_scene_ids"]))
print(f"\n{'OK' if not errors else 'FAILED'}: {len(errors)} structural errors")
if a.json:
    json.dump(report | {"errors": errors}, open(a.json, "w"), indent=2)
sys.exit(1 if errors else 0)

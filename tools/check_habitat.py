"""Phase E check: load an LH-VLN test episode's HM3D scene with the official SceneSimulator,
render RGB/depth, look up the goal via semantics, and execute real actions."""
import os, sys, gzip, json, argparse, types
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.path.expanduser("~/jeewan_space/nav_isaac_sim/fantasy-vln"))
ap.add_argument("--batch", default="batch_7"); ap.add_argument("--episode", default="episode_27")
ap.add_argument("--out", default="/tmp/habitat_check")
a = ap.parse_args()
os.chdir(a.repo); sys.path.insert(0, "lhvln")
import numpy as np
from habitat_base.simulation import SceneSimulator
ep = json.load(gzip.open(f"lhvln/data/episode_task/{a.batch}.json.gz", "rt"))[a.episode]
cfg = ep["lh_task"]
# same preprocessing as utils.dataset.EpisodeDataset
cfg["Object"] = [t[9:-2].split("_")[0] for t in cfg["Subtask list"] if "Move_to" in t]
cfg["Region"] = [t[9:-2].split("_")[1] for t in cfg["Subtask list"] if "Move_to" in t]
args = types.SimpleNamespace(scene="lhvln/data/hm3d/", success_dis=1, max_step=500, episode_data=True,
    scene_dataset="lhvln/data/hm3d/hm3d_annotated_basis.scene_dataset_config.json")
sim = SceneSimulator(args, cfg)
o = sim.sim.get_sensor_observations()
print("SCENE", sim.cfg.sim_cfg.scene_id)
print("SENSORS", {k: (v.shape, str(v.dtype)) for k, v in o.items()})
print("SEMANTIC levels/regions/objects", len(sim.sim.semantic_scene.levels), len(sim.sim.semantic_scene.regions), len(sim.sim.semantic_scene.objects))
print("TARGETS", cfg["Object"], "geo dis to stage-1 target %.2f m" % sim.info["geo dis"])
d = o["depth_sensor_f"]; print("DEPTH front min/median/max %.2f %.2f %.2f m" % (d[d > 0].min(), np.median(d[d > 0]), d.max()))
p0 = sim.agent.get_state().position.copy()
obs, done, info = sim.actor("stop")          # step -1 initial observation, as in HabitatAgent.validate
for act in ["move_forward", "turn_left", "move_forward"]:
    obs, done, info = sim.actor(act)
p1 = sim.agent.get_state().position
print("MOVED %.3f m after forward/left/forward; step=%d, geo dis now %.2f m" % (np.linalg.norm(p1 - p0), sim.step, info["geo dis"]))
os.makedirs(a.out, exist_ok=True)
for n, im in zip(["left", "front", "right"], obs): im.save(f"{a.out}/{n}.png")
print("SAVED", a.out, [im.size for im in obs]); sim.close(); print("HABITAT_OK")

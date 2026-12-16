"""Phase D check: load FantasyVLN with the repo's My_VLM_NavModel and run one real step() on 3 views."""
import os, sys, time, argparse
ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", default=os.path.expanduser("~/jeewan_space/nav_isaac_sim/checkpoints/FantasyVLN"))
ap.add_argument("--views", required=True, help="dir with left.png front.png right.png")
ap.add_argument("--instruction", default="Take the bag from the laundry room to the table in the kitchen and then pick up the bottle from the kitchen")
a = ap.parse_args()
repo = os.path.expanduser("~/jeewan_space/nav_isaac_sim/fantasy-vln"); sys.path.insert(0, os.path.join(repo, "lhvln"))
import torch
from NavModel.VLMModel import My_VLM_NavModel
t0 = time.time(); m = My_VLM_NavModel(a.checkpoint, torch.device("cuda:0"), use_ddp=False)
print(f"LOADED in {time.time()-t0:.1f}s device={m.model.device} dtype={m.model.dtype} params={sum(p.numel() for p in m.model.parameters())/1e9:.2f}B "
      f"gpu_alloc={torch.cuda.memory_allocated()/2**30:.1f}GiB lm_head_nonzero={bool(m.model.lm_head.weight.abs().sum()>0)}")
raw = {}
orig = m.processor.batch_decode
m.processor.batch_decode = lambda *x, **k: raw.setdefault("t", orig(*x, **k))
views = [os.path.join(a.views, f"{n}.png") for n in ("left", "front", "right")]
for i in range(2):
    raw.clear(); torch.cuda.synchronize(); t0 = time.time()
    acts, _ = m.step([{"instruction": a.instruction, "view_feats": views, "stop_count": 0}])
    torch.cuda.synchronize()
    print(f"STEP {i}: {1000*(time.time()-t0):.0f} ms  raw={raw['t'][0]!r}  actions={acts}")
print(f"PEAK_GPU {torch.cuda.max_memory_allocated()/2**30:.1f}GiB"); print("MODEL_OK")

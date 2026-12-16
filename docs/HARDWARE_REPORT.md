# Hardware compatibility report

Collected 2026-12-13 with `nvidia-smi`, `lscpu`, `free`, `df`, and PyTorch / Habitat-Sim probes.

| Item | Value |
|---|---|
| OS | Ubuntu 24.04.4 LTS, kernel 6.17.0-29-generic |
| GPU | 1 × NVIDIA GeForce RTX 5090, 32,607 MiB, compute capability **12.0 (Blackwell, sm_120)** |
| Driver | 580.159.03 (reports CUDA 13.0) |
| System CUDA toolkit | nvcc 12.0 (not used: every package ships its own CUDA runtime) |
| CPU | AMD Ryzen 9 9950X3D (8 logical CPUs visible to this system) |
| RAM | 123 GiB |
| Disk | 3.6 TB root volume, about 215 GB free after setup |
| Conda | 26.9.4 (miniconda3) |
| Other conda envs | gdino, insid3, isaacsim, latex, sam3, surgcount (none modified) |

## Compatibility findings

| Component | Official spec | Works on this machine? | Action taken |
|---|---|---|---|
| PyTorch | torch 2.6.0 | **No.** The 2.6 wheels contain no `sm_120` kernels | Used **torch 2.7.1+cu128**, the first release with `sm_120`, which also still supports Python 3.9 |
| Habitat-Sim | 0.3.1 headless (conda) | Yes. EGL rendering on the RTX 5090 works | None |
| CUDA runtime vs driver | cu12.x runtimes | Yes. Driver 580 runs all CUDA 12.x runtimes | None |
| Model in bf16 | — | Yes. Loads at 15.5 GiB, peaks at about 17 GiB with 23 images | None |

Checks that passed: `torch.cuda.get_arch_list()` includes `sm_120`; a bf16 matmul on GPU works; the model forward pass runs; Habitat renders 8 sensors at 512×512.

## GPU layout: official vs this machine

The official `eval.sh` runs inference on `RUN_GPU_IDS` (one process per GPU) and Habitat on a separate `HAB_GPU_ID`. It sets `CUDA_VISIBLE_DEVICES="<run_gpu>,<hab_gpu>"`, and `habitat_base/config.py` hardcodes `sim_cfg.gpu_device_id = 1`.

This machine has one GPU, so the model and Habitat share GPU 0. That needs one change: `config.py` now reads `HAB_GPU_DEVICE` from the environment. The default is still `1`, so the official layout is unchanged; on this machine you set `HAB_GPU_DEVICE=0`. This affects only which GPU renders. It does **not** change model behavior: no CPU offload, no quantization, and the same bf16 weights.

Memory budget on the single GPU: model 15.5 GiB + generation peak about 1.5 GiB + Habitat about 1–2 GiB, which fits in 32 GiB with headroom. Running several eval processes in parallel on one GPU was not tested.

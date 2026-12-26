---
name: lama-inpainting
description: >-
  Official advimman/lama (Big-LaMa FFC-ResNet18) engineering runbook for this repository.
  Use whenever modifying, debugging, or benchmarking LaMa inpainting, mask sizing/dilation,
  ROI scaling, multi-scale feature refinement (refine=True), boundary seams, or face/subject
  distortion in photos or videos.
---

# LaMa Official Inpainting Runbook (`advimman/lama`)

Operational guidelines distilled from the official [advimman/lama](https://github.com/advimman/lama) repository (`big-lama`, `saicinpainting/evaluation/refinement.py`, `configs/prediction/default.yaml`) and adapted to the TorchScript `big-lama.pt` runtime in [lama_service.py](../../../lama_service.py).

## Core Engineering Rules

1. **Respect the `256x256` / `stride=8` FFC bottleneck when choosing scale:**
   - `big-lama` uses `n_downsampling=3` (bottleneck stride `8 px`) and `18` `FFCResnetBlock`s (`ratio_gin=0.75`).
   - **Thin strokes (`dt_max <= 3.5 px`, e.g., thin text/grids on `< 1080p` images):** Use `2x` ROI upscaling (`INTER_CUBIC` image, `INTER_NEAREST` mask + `1 px` sub-pixel guard) so `1–3 px` lines do not collapse inside the `stride=8` bottleneck.
   - **Medium/wide holes (`dt_max > 3.5 px`, e.g., dense logos, opaque seals, manual brush patches):** Do **NOT** blindly upscale `2x` with bicubic blur (which doubles hole diameter with zero real high-frequency detail). Run at **native `1x` resolution** and enable **Multi-Scale Feature Refinement (`refine=True`)** on photos.

2. **Use Official Multi-Scale Feature Refinement (`refine=True`) on complex/wide patches:**
   - The TorchScript `big-lama.pt` loaded by `simple-lama-inpainting` exposes `model.model.generator.model` (`36` sequential layers):
     - Front encoder (`layers 0..4`): outputs `(z1_local, z2_global_fft)`.
     - Rear FFC blocks + decoder (`layers 5..35`): differentiable with PyTorch autograd (`MAX DIFF == 0.0` vs full forward).
   - For photos with wide/complex masks, optimize `(z1, z2)` with Adam (`lr=0.002`, `n_iters=10–15`) minimizing known-pixel boundary `L1(pred[mask == 0], image[mask == 0])` plus multi-scale `L1(pyrdown(pred)[mask_eroded], ref_low[mask_eroded])`.
   - For video streaming (`video_service.py`), keep `refine=False` by default for real-time FPS, relying on temporal mask coherence + optical flow stabilization.

3. **Padding, Memory Budget, and Zero Outside-Mask Leakage:**
   - Always pad tensors to `modulo=8` with `mode="reflect"` (matching `pad_tensor_to_modulo` in `advimman/lama`) and crop back to exact `(H, W)`.
   - Respect `px_budget = 1_800_000` (`~1340x1340` per ROI) when running `refine=True` to avoid CUDA OOM.
   - Always preserve pixels outside `binary_mask > 0` bit-for-bit (`outside_mask_max_diff == 0`).

4. **Enforce `Places365` Domain Boundaries (Face Protection):**
   - `big-lama` (`big-lama.yaml`) is trained exclusively on `Places365-Standard` (landscapes, foliage, dirt, architecture), **not** `CelebA-HQ` (`big-lama-celeba.yaml`).
   - Never allow wide automatic residual/confetti masks to run `Places365` `big-lama` over detected human faces; rely on mathematical Step 1 unblending over faces and restrict thin-stroke masks on faces to minimal dilation (`<= 1 px`) outside high-contrast eye/mouth edges.

## Reference Documentation

- Full official architecture, TorchScript layer map, `refinement.py` equations, and `Places365` vs `CelebA-HQ` notes:
  [advimman_lama_reference.md](./references/advimman_lama_reference.md)

## Verification & Benchmarking

Run the skill benchmark script to verify TorchScript layer split, autograd integrity, and compare standard vs. adaptive-scale vs. `refine=True` on real ROIs (writes diagnostics only to `debug_eval/`, never touches `output/`):

```powershell
.\venv\Scripts\python.exe .agents\skills\lama-inpainting\scripts\inspect_and_benchmark_lama.py
```

After any change to `lama_service.py` or `alpha_unblending.py`, verify the 4 quality gates via:

```powershell
.\venv\Scripts\python.exe eval_pipeline.py --suite real
```

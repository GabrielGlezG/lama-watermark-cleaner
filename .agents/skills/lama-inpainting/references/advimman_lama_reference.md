# Official `advimman/lama` Technical Reference

Distilled from [https://github.com/advimman/lama](https://github.com/advimman/lama) (`README.md`, `configs/prediction/default.yaml`, `configs/training/big-lama.yaml`, `configs/training/big-lama-celeba.yaml`, `saicinpainting/training/modules/ffc.py`, `saicinpainting/evaluation/refinement.py`, `saicinpainting/evaluation/data.py`).

## 1. Architecture (`big-lama.yaml` — 51M Parameters)

- **Generator**: `FFCResNetGenerator` (`input_nc=4` = `[masked_RGB, mask]`, `output_nc=3`, `ngf=64`).
- **Downsampling (`n_downsampling=3`)**: 3 stride-2 downsampling blocks -> bottleneck spatial stride = `8 px`, feature channels = `512`.
- **Bottleneck (`n_blocks=18`)**: 18 `FFCResnetBlock`s with `ratio_gin=0.75, ratio_gout=0.75, enable_lfu=false`.
  - `25%` local spatial convolution branch (`z1`, 128 channels).
  - `75%` global spectral Fast Fourier Convolution branch (`z2`, 384 channels) giving an image-wide receptive field from the first bottleneck block.
- **Output Activation**: `Sigmoid` in `[0, 1]`.

### TorchScript `big-lama.pt` Internal Layer Map (`simple-lama-inpainting`)

Inside `SimpleLama().model.model.generator.model` (`36` sequential modules):
- **Front Encoder (`0..4`)**:
  - `0`: `ReflectionPad2d`
  - `1..3`: `FFC_BN_ACT` (single tensor -> single tensor)
  - `4`: `FFC_BN_ACT` (outputs tuple `(z1, z2)`)
- **Rear FFC + Decoder (`5..35`)**:
  - `5..22`: 18 `FFCResnetBlock`s taking two positional tensors `(z1, z2)` and returning `(z1, z2)`.
  - `23`: `ConcatTupleLayer` taking `(z1, z2)` -> single tensor.
  - `24..35`: `ConvTranspose2d`, `BatchNorm2d`, `ReLU` (`_26.forward`, `_26.forward1`, `_26.forward2` in TorchScript), `ReflectionPad2d(3)`, `Conv2d(64, 3, 7)`, `Sigmoid`.
- **Verified parity**: Running `0..4` then `5..35` matches `generator(x)` bit-for-bit (`max_abs_diff == 0.0`) and supports PyTorch autograd through `(z1, z2)` on CUDA.

## 2. Official Multi-Scale Feature Refinement (`refine=True`, PR #112 / arXiv:2206.13644)

From `configs/prediction/default.yaml` and `saicinpainting/evaluation/refinement.py`:

```yaml
refine: False
refiner:
  modulo: 8
  n_iters: 15
  lr: 0.002
  min_side: 512
  max_scales: 3
  px_budget: 1800000
```

### Algorithm Summary
1. **Pyramid Construction (`_get_image_mask_pyramid`)**:
   - Clamp `H * W <= px_budget` if needed.
   - Build coarse-to-fine pyramid of `(image, mask)` using Gaussian blur `(5x5, sigma=1.0)` + bilinear downscale (`_pyrdown`) and mask downscale (`_pyrdown_mask`).
2. **Coarse-to-Fine Latent Optimization (`_infer`)**:
   - At the coarsest scale (`ref_lower_res is None`), run a single forward pass to obtain the globally consistent coarse prediction.
   - At each finer scale:
     - Compute initial latent features `(z1, z2) = forward_front(cat([image * (1 - mask), mask], dim=1))` with `torch.no_grad()`.
     - Optimize `(z1, z2)` via `Adam([z1, z2], lr=0.002)` for `n_iters` steps (`10–15` steps):
       - `pred = forward_rear(z1, z2)`
       - `loss_known = mean(|pred[mask == 0] - image[mask == 0]|)` (anchors decoder continuity to true surrounding pixels).
       - `loss_ms = mean(|pyrdown(pred)[mask_down_eroded] - ref_lower_res[mask_down_eroded]|)` (anchors interior structure to the coarse global FFC prediction).
     - Final composite: `inpainted = mask * pred + (1 - mask) * image`.

## 3. Domain Limits (`Places365` vs `CelebA-HQ`)

- `big-lama.yaml` trains on **Places365-Standard** (outdoor nature, buildings, streets, indoor rooms).
- `big-lama-celeba.yaml` is a separate model trained on **CelebA-HQ** for faces.
- Consequence: Using `Places365` `big-lama` over small human faces (`15–35 px`) risks melting eyes, mouths, or noses. Keep faces protected in Step 2 so Step 1 mathematical unblending preserves true facial pixels.

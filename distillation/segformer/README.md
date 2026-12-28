# Linear probe: frozen ViT patch tokens → Cityscapes semantics (SegFormer-B5 teacher)

**Is I-JEPA or DINOv3 a good foundation for a SegFormer-style task?** Both backbones stay frozen, and
the only trained part is a simple linear layer on their patch tokens. If a linear head can recover
most of a dedicated segmentation network's output, the features already carry the task. SegFormer-B5
(a supervised Cityscapes model, 85 M parameters) is the reference and also the teacher.

How it is done:

1. **A simple linear task head.** One 1×1 conv (19·D + 19 parameters) on standardized tokens,
   followed by an exact bilinear upsampling to SegFormer's output grid, written as two fixed matrices.
   The same head is used for both backbones.
2. **Distillation from SegFormer.** The head is trained on a mix of the gtFine labels and SegFormer's
   temperature-softened logits, L = α·CE + (1 − α)·τ²·KL. The mix (α), the temperature (τ) and the
   optimizer settings are tuned per backbone with Optuna, so neither backbone is judged on bad
   hyperparameters.
3. **Measurement.** Per-class IoU, mIoU and pixel accuracy on all 500 val frames, for each head and
   for SegFormer under the same protocol, plus a frame-by-frame viewer of each model's errors.

**Result:** DINOv3 is a good foundation and I-JEPA is not, at least for a linear head.

| | val mIoU | share of SegFormer |
|---|---|---|
| SegFormer-B5 (reference) | 0.778 | 100 % |
| DINOv3 ViT-L/16 + linear head | **0.722** | 93 % |
| I-JEPA ViT-g/16 + linear head | 0.419 | 54 % |

DINOv3's head gets 93 % of SegFormer's mIoU from about 19 k trained parameters. I-JEPA's tokens,
even standardized and tuned, lose the thin and rare classes almost entirely (see Observations).

The stack is Julia (Lux, Reactant + Enzyme on the GPU) for training and evaluation, with Python
(uv, PyTorch, transformers) only for the teacher and Optuna.

![frame 42: image | gtFine; SegFormer | errors; DINOv3 probe | errors; I-JEPA probe | errors](output/results/frame_042.png)

## Architecture

```mermaid
flowchart TB
    RGB["Cityscapes RGB<br/>2048×1024 → 1024×512"]

    subgraph cache["offline caches · run once"]
        direction LR
        DINO["DINOv3 ViT-L/16 · frozen"] --> TOK[("tokens f: D×64×32")]
        JEPA["I-JEPA ViT-g/16 · frozen"] --> TOK
        SEG["SegFormer-B5 teacher · frozen<br/>python/cache.py"] --> LOG[("logits T: 256×128×19")]
        GT[("gtFine trainIds y<br/>256×128, 255 = ignore")]
    end

    RGB --> DINO
    RGB --> JEPA
    RGB --> SEG

    subgraph probe["src/probe.jl · Lux + Reactant + Enzyme"]
        direction LR
        NORM["standardize<br/>(f − μ) ⊘ σ"] --> LIN["1×1 conv<br/>W ∈ ℝ^(19×D), b"] --> UP["bilinear ×4<br/>S = A_W z A_Hᵀ"] --> LOSS["L = α L₁ + (1 − α) L₂<br/>L₁ = CE(S, y) · L₂ = τ² KL(T/τ ‖ S/τ)"]
    end

    TOK --> NORM
    LOG --> LOSS
    GT --> LOSS

    OPT["src/sweep.jl · Optuna TPE + MedianPruner<br/>η, λ, τ, α"] <-.->|"hparams ⇄ val mIoU"| LOSS
    LOSS -.-> TB["TensorBoard · output/logs/runs"]
    LOSS --> WTS[("output/weights/probe_*.jld2<br/>W, b, μ, σ")]
    WTS --> VIZ["src/visualize.jl · Makie + Bonito"]
    cache --> VIZ
```

## Model

Patch tokens $f \in \mathbb{R}^{D \times 64 \times 32}$ (stride 16 on the 1024×512 half-res frame):

- DINOv3 ViT-L/16, $D = 1024$ (`feat=dino`)
- I-JEPA ViT-g/16, $D = 1408$ (`feat=jepa`)

Optional standardization (`norm=1`), with per-dimension $\mu, \sigma \in \mathbb{R}^D$ estimated from
the tokens of 256 train frames:

$$\tilde f = (f - \mu) \oslash \sigma$$

The probe is a `Dense(D => 19)` on dim 1, i.e. a 1×1 conv with $19D + 19$ parameters:

$$z = W \tilde f + b, \qquad W \in \mathbb{R}^{19 \times D},\ b \in \mathbb{R}^{19}$$

The logits are upsampled to the teacher's 256×128 grid by PyTorch-style bilinear interpolation
(align_corners = false). Bilinear is linear, so it is applied after the Dense, on 19 channels, as two
fixed matrices:

$$S_{w'h'c} = \sum_{w,h} (A_W)_{w'w}\,(A_H)_{h'h}\, z_{cwh}, \qquad A_W \in \mathbb{R}^{256 \times 64},\ A_H \in \mathbb{R}^{128 \times 32}$$

## Loss

With $\Omega$ the 256×128 output pixels, $\Omega_y = \{p \in \Omega : y_p \ne 255\}$ the labeled ones,
$T$ the SegFormer-B5 logits and $\sigma_\tau(x) = \mathrm{softmax}(x/\tau)$:

$$\mathcal{L}_1 = \frac{1}{|\Omega_y|} \sum_{p \in \Omega_y} -\log \mathrm{softmax}(S_p)_{y_p} \qquad \text{(supervised, gtFine)}$$

$$\mathcal{L}_2 = \frac{\tau^2}{|\Omega|} \sum_{p \in \Omega} \mathrm{KL}\big(\sigma_\tau(T_p)\,\|\,\sigma_\tau(S_p)\big) \qquad \text{(distillation, teacher)}$$

$$\mathcal{L} = \alpha\,\mathcal{L}_1 + (1 - \alpha)\,\mathcal{L}_2$$

$\alpha = 1$ is pure labels and $\alpha = 0$ is pure teacher. $y$ is the gtFine trainIds subsampled to
256×128 (`gt[2:4:end, 2:4:end]`).

Defaults: $\tau = 2$, $\alpha = 0.5$, $\eta = 10^{-3}$ (Adam, or AdamW when $\lambda > 0$), batch 25,
20 epochs, constant $\eta$. $\tau$ and $\alpha$ enter the compiled step as data, so changing them never
recompiles.

## Eval

On val (500 frames) at 128×256, a confusion matrix against gtFine gives per-class IoU and mIoU, for
both the probe and the teacher. The teacher's 0.778 is the sanity check. Agreement with the teacher's
argmax is also reported as an mIoU.

## Results (val, 128×256, vs gtFine)

| run | mIoU | pixel acc |
|---|---|---|
| teacher SegFormer-B5 (half res) | 0.778 | 0.959 |
| DINOv3, raw tokens, 20 ep, defaults | 0.708 | 0.939 |
| I-JEPA, raw tokens, 20 ep, defaults | 0.390 | 0.868 |
| DINOv3, `norm=1`, 20 ep, Optuna best (η 1.74e-3, λ 3.56e-3, τ 1.05, α 0.9945) | **0.722** | 0.942 |
| same, `precision=bf16` | 0.722 | 0.942 |
| I-JEPA, `norm=1`, 20 ep, Optuna best (η 3.73e-3, λ 3.86e-4, τ 1.00, α 0.763) | **0.419** | 0.881 |

The sweep bests at 10 epochs were DINOv3 0.723 and I-JEPA 0.422, from 40 trials each. Per-class
tables are in `output/results/val_iou_{dino,jepa}_norm.tsv`.

Observations:

- Both Optuna bests put most of the weight on CE (α near 1 for DINOv3, 0.76 for I-JEPA) and τ ≈ 1.
  A linear head cannot copy the teacher's sharp boundaries, so the soft targets add little beyond
  the labels.
- I-JEPA's raw tokens have ‖f‖ ≈ 35.6, against DINOv3's ≈ 9.1, with large per-dimension offsets, so
  use `norm=1`. Standardization is a large gain early on: DINOv3 reaches 0.66 after one epoch with
  it and 0.35 without it.
- Even standardized and tuned, I-JEPA's last-layer tokens are far less linearly separable for these
  classes. Thin and rare classes collapse (train 0.06, motorcycle 0.05).
- BF16 gives the same mIoU as FP32 (0.7223 vs 0.7222) and no speed-up. The step is host-I/O bound:
  about 100 MB of tokens per batch for 19k parameters.

## Layout

| path | what |
|---|---|
| `src/probe.jl` | `Config`, `load_data`, `train` (Reactant + Enzyme, `Training.single_train_step!`), CLI `main` |
| `src/sweep.jl` | Optuna ask-and-tell driver through PythonCall; includes `probe.jl` |
| `src/visualize.jl` | side-by-side viewer (web or PNG) from the saved weights |
| `src/NpyMmap.jl` | zero-copy `.npy` memmaps (dims reversed vs numpy) |
| `python/cache.py` | runs the SegFormer-B5 teacher once over Cityscapes and caches the logits |
| `scripts/final_runs.sh` | the final 20-epoch runs with the Optuna-best hyperparameters |
| `Project.toml`, `Manifest.toml` | Julia env |
| `pyproject.toml`, `uv.lock` | Python env (torch, transformers, optuna, tensorboard) |
| `output/weights/` | the trained heads `probe_{dino,jepa}_norm[_bf16].jld2`: W (19×D), b, μ, σ, hparams, val mIoU |
| `output/results/` | per-class IoU of the final heads vs SegFormer (`val_iou_<tag>.tsv`) and the frame-42 figure shown above |
| `output/logs/` | `optuna.db`, per-trial `sweep_<study>.tsv`, TensorBoard `runs/`, console logs of the runs |

## Data

The inputs are memmapped `.npy` caches. They are not in this repo.

| input | path | made by |
|---|---|---|
| DINOv3 tokens | `/cache/embed/cityscape/dinov3/dinov3-vitl16-pretrain-lvd1689m/<split>.patch.npy` | the embedding cache (not included) |
| I-JEPA tokens | `/cache/embed/cityscape/ijepa/ijepa_vitg16_22k/<split>.tokens.npy` | the embedding cache (not included) |
| gtFine trainIds, image paths | `/cache/embed/cityscape/<split>/{gt_trainid,paths}.npy` | the embedding cache (not included) |
| teacher logits | `/cache/tmp/segformer/<split>.logits.npy` | `python/cache.py` |

## Run

Run everything from this directory. The Julia shebangs set `GLIBC_TUNABLES=glibc.rtld.execstack=2`
(needed when PythonCall loads uv's libpython), the thread count, and `--project=@.`. Arguments are
`key=value`, and Greek keys are typed in Greek.

Set up both environments:

With the master CMake (`~/workspace/CMakeLists.txt`, build dir `~/workspace/build`) the whole chain is one target:
`ninja gh_notebooks.distillation.segformer` builds the input caches (`embed.cityscape`, `embed.cityscape.segformer`),
the envs (`.instantiate`), the three final heads (`.final_dino`, `.final_jepa`, `.final_dino_bf16`) and the figure
(`.figure`); `.sweep_dino` / `.sweep_jepa` run the Optuna studies. Training and figure steps run only when their output
is missing, so delete a `probe_*.jld2` to retrain it. See `CMakeLists.txt`.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

```bash
uv sync
```

Cache the teacher logits (once):

```bash
uv run python/cache.py
```

Train one probe:

```bash
src/probe.jl feat=dino norm=1
```

```bash
src/probe.jl feat=jepa norm=1 τ=2 α=0.5 η=1e-3 λ=1e-4 epochs=20
```

| key | default | meaning |
|---|---|---|
| `feat` | `dino` | `dino` (DINOv3 ViT-L/16) or `jepa` (I-JEPA ViT-g/16) |
| `epochs` | 20 | runs with fewer than 10 epochs never write `output/results/` or `output/weights/` |
| `batch` | 25 | must divide 2975 and 500 (5, 25, …) |
| `η` | 1e-3 | learning rate |
| `λ` | 0 | AdamW weight decay (0 → plain Adam) |
| `τ` | 2 | KD temperature |
| `α` | 0.5 | weight of L₁ = CE; L₂ = τ²KL gets 1 − α |
| `norm` | 0 | 1 = standardize tokens per dimension |
| `precision` | `fp32` | `bf16` = BF16 matmul, FP32 master weights and FP32 loss/softmax |
| `tag` | | suffix for the run name and output files |

Optuna sweep: TPE with 40 trials of 10 epochs, a MedianPruner on val mIoU every 2 epochs, η and λ
log-uniform, τ ∈ [1, 4], α ∈ [0, 1]. The study lives in `output/logs/optuna.db` and resumes if rerun.

```bash
src/sweep.jl feat=dino trials=40 epochs=10
```

Final runs with the best hyperparameters:

```bash
scripts/final_runs.sh
```

TensorBoard:

```bash
uv run tensorboard --logdir output/logs/runs --host 127.0.0.1 --port 6006
```

Viewer (image | gtFine; SegFormer | errors; DINOv3 probe | errors; I-JEPA probe | errors), with a
frame slider and per-frame mIoU, served by WGLMakie + Bonito on http://127.0.0.1:8050:

```bash
src/visualize.jl
```

A static PNG of one frame instead (CairoMakie, no server):

```bash
src/visualize.jl png=output/results/frame_042.png frame=42
```

In the error maps, wrong pixels are drawn in the predicted class's color, correct pixels are black and
ignored pixels are gray.

## Notes

- α convention: α weights CE. The early Optuna studies `dino_norm` / `jepa_norm` in `output/logs/optuna.db`
  and the `α` stored in `output/weights/probe_*_norm*.jld2` use the older convention, where α weighted KL;
  convert with α = 1 − α_old. The α values in the results table above are already converted. New
  sweeps write to `<feat>_norm_alphaCE`.

- The host buffers are Float32. Reactant cannot convert a traced Float16
  (`Float32(::TracedRNumber{Float16})` has no method), so the fp16 memmaps are widened on the host.
- `precision=bf16` casts inside the compiled objective, so Enzyme differentiates through the casts
  and the optimizer gets FP32 gradients.

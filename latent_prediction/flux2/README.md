# How much of the picture is left in DINOv3 and I-JEPA tokens?

A frozen encoder turns an image into patch tokens. A small transformer learns to predict, from those tokens alone, the
latent that the FLUX.2 VAE gives the same image. The frozen FLUX.2 decoder, which never saw the predictor, then turns
the prediction into a picture. What is missing from that picture is what the predictor could not recover from the tokens.

![input, FLUX.2 VAE alone, from DINOv3 tokens, from I-JEPA tokens](output/results/examples.png)

*Held-out ImageNet val images. The second column is the VAE's own reconstruction, the best any prediction can do.*

| frozen encoder | R² (mean over channels) | R² (pooled) | cosine | unexplained, 1 − R² |
|---|---:|---:|---:|---:|
| I-JEPA ViT-g/16 | **0.654** | **0.655** | **0.802** | 0.346 |
| DINOv3 ViT-L/16 | 0.637 | 0.637 | 0.790 | 0.363 |

Layout, objects and shapes survive in both. In the pictures I-JEPA also keeps more of the colour (the rabbit and its grass)
and texture. That is the reverse of [`distillation/segformer`](../../distillation/segformer/README.md), where a linear head on
the same two encoders gets 0.722 mIoU from DINOv3 and 0.419 from I-JEPA.

This is latent prediction, not distillation: the target is another network's encoding of the same image, not a teacher's
answer to the same task.

## Method

```mermaid
flowchart LR
    x["image x<br/>3×224×224"] --> E["DINOv3 or I-JEPA<br/>(frozen)"] --> Z["tokens<br/>D×196"] --> g["predictor g<br/>(trained)"] --> P["predicted latent<br/>128×196"]
    x --> V["FLUX.2 VAE encoder<br/>(frozen)"] --> T["true latent<br/>128×196"]
    P --> L(("L2 loss"))
    T --> L
    P --> Dec["FLUX.2 decoder<br/>(frozen, viewing only)"] --> y["picture"]
```

Both encoders and the packed latent use the same 14×14 grid, so token $t$ and latent $t$ cover the same 16×16 pixels.

- **Tokens** $Z_{\text{enc}} \in \mathbb{R}^{D \times 196}$, each channel standardized with its mean and standard deviation over
  `val[0:4096]`. DINOv3 ViT-L/16 has $D = 1024$ (CLS and the 4 registers dropped), I-JEPA ViT-g/16 has $D = 1408$.
- **Target** $Z_{\text{flux}} \in \mathbb{R}^{128 \times 196}$: the mean of the FLUX.2-dev VAE encoder, $32 \times 28 \times 28$, packed
  $2 \times 2$ to $128 \times 14 \times 14$ and normalized with the VAE's own BatchNorm statistics, as in the FLUX.2 pipeline.

## Model

$\mathrm{Dense}(D \to 384)$, a learned position embedding, 6 pre-norm transformer blocks (6 heads, MLP 4×), LayerNorm,
$\mathrm{Dense}(384 \to 128)$: 11.2 M parameters for DINOv3, 11.3 M for I-JEPA. With `--depth 0` it is one
$\mathrm{Dense}(D \to 128)$ per token, a linear baseline (not run).

## Loss

$$\hat Z_{\text{flux}} = g_\phi(Z_{\text{enc}}), \qquad
\mathcal{L} = \frac{1}{196 \cdot 128} \sum_{t=1}^{196} \sum_{c=1}^{128} \left(\hat z_{ct} - z_{ct}\right)^2$$

An L2 loss makes $g_\phi$ learn the conditional mean $\mathbb{E}[Z_{\text{flux}} \mid Z_{\text{enc}}]$. Where the tokens leave several
textures possible, the prediction is their average, which decodes as blur or a regular weave.

## Training

AdamW ($\beta = (0.9, 0.95)$, weight decay 0.05), gradient clipping at norm 1, learning rate $5 \times 10^{-4}$ with 1000 warmup
steps and cosine decay, batch 128, 20 000 steps: 2.56 M images, two passes over ImageNet train.

Nothing is cached. The encoders run live in PyTorch inside the Julia process (PythonCall), and the predictor trains in Lux
with Reactant + Enzyme in BF16, with FP32 master weights, Adam moments and loss. Each batch mixes 8 class tars, and the encoded pairs
go through an 8192-entry shuffle buffer on the GPU. On an RTX PRO 6000 Blackwell it runs at about 610 img/s with DINOv3 (1.2 h) and
390 img/s with I-JEPA (1.8 h).

## Eval

On 5120 held-out images, `val[10000:15120]`, disjoint from the images behind the token statistics:

$$R^2_c = 1 - \frac{\sum_{n,t} (\hat z_{ctn} - z_{ctn})^2}{\sum_{n,t} (z_{ctn} - \bar z_c)^2}$$

averaged over the 128 channels ("mean") or with the sums taken over all channels ("pooled"), and the mean cosine between
predicted and true latent tokens.

## Results

R² (mean over channels) by training step:

| step | 1000 | 2000 | 4000 | 6000 | 8000 | 10 000 | 15 000 | 20 000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I-JEPA | 0.471 | 0.552 | 0.600 | 0.619 | 0.630 | 0.638 | 0.650 | 0.654 |
| DINOv3 | 0.473 | 0.546 | 0.591 | 0.607 | 0.616 | 0.623 | 0.633 | 0.637 |

- They tie at step 1000. I-JEPA is ahead at every later evaluation and passes DINOv3's final value by step 10 000.
- I-JEPA leaves 4.8 % less of the latent's variance unexplained (0.346 against 0.363).
- A likely reason is that DINOv3 is trained to ignore colour jitter, blur and solarization, while I-JEPA uses no photometric augmentation.
  This is not a controlled comparison: I-JEPA is also the larger model (1.0 B parameters against 0.3 B) with wider tokens.
- R² per grid cell is in `output/results/r2_*.txt`. For DINOv3 it falls slowly from the top rows (0.65) to the bottom (0.63). I-JEPA
  is best in the centre (0.68), and its second and twelfth columns are lower than their neighbours in nearly every row, which was not
  investigated.

## Layout

| path | what |
|---|---|
| `src/train.jl` | training: frozen encoders, shuffle buffer, compiled step, evaluation, TensorBoard |
| `src/evaluate.jl` | R² of saved weights on the held-out images, next to the recorded value |
| `src/figure.jl` | the picture above, for any val images or image files |
| `src/FluxLatent.jl`, `src/model.jl` | Python bridge, metrics, checkpoints; the predictor |
| `python/pyside.py` | image loading, the frozen encoders, the FLUX.2 VAE |
| `output/weights/` | `dino.jls`, `ijepa.jls`: predictor weights, token statistics, config (Julia `Serialization`) |
| `output/results/` | `r2_*.txt` and the figure |
| `output/logs/` | `dino/`, `ijepa/`: TensorBoard events, `log.csv`, `train.log` of the two runs |

## Data

| input | path |
|---|---|
| ImageNet (ILSVRC2012 train tars, val JPEGs) and its loader | `/data/datasets/imagenet` (not included) |
| `facebook/dinov3-vitl16-pretrain-lvd1689m`, `facebook/ijepa_vitg16_22k`, the VAE of `black-forest-labs/FLUX.2-dev` | HF cache, `/cache/hf` (not included) |

## Run

From this directory. With the master CMake (`~/workspace`), `ninja gh_notebooks.latent_prediction.flux2` does all of it; training and the
figure run only when their output is missing. See `CMakeLists.txt`.

```bash
uv sync
```

```bash
JULIA_CONDAPKG_BACKEND=Null JULIA_PYTHONCALL_EXE=$PWD/.venv/bin/python julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

```bash
src/train.jl --encoder dino
```

```bash
src/evaluate.jl --encoder dino
```

```bash
src/figure.jl --image photo.jpg --output photo_panel.png
```

```bash
uv run tensorboard --logdir output/logs --host 127.0.0.1 --port 6006
```

## Notes

- I-JEPA's HF `preprocessor_config` says to normalize pixels with 0.5 / 0.5. The model was trained with the ImageNet mean and
  standard deviation, so those are used here.
- The scripts' shebang sets `GLIBC_TUNABLES=glibc.rtld.execstack=2`, because glibc 2.43 otherwise refuses to load uv's `libpython` into
  Julia, and `JULIA_NUM_THREADS=1`, because with many Julia threads the process deadlocked inside PyTorch's DataLoader.
- The first call with a new image count compiles the VAE encoder, which takes a minute or two.
- The DINOv3 run stopped before step 10 000 and was resumed from its step-9000 checkpoint, Adam moments included.

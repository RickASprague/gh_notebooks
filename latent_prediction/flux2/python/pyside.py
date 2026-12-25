"""Python side, called from Julia through PythonCall: image loading and the frozen PyTorch models.

Everything trainable lives in Julia. This module only
  - loads images (ImageNet train tars, val JPEGs, or a single file),
  - runs the frozen encoders:  DINOv3 ViT-L/16 or I-JEPA ViT-g/16 -> input tokens,  FLUX.2 VAE encoder -> target
    latent,
  - runs the frozen FLUX.2 VAE decoder on a (predicted) latent -> image.

Token layout handed to Julia (torch row-major B x 196 x D == Julia column-major D x 196 x B):
  enc  : B x 196 x D, the encoder's patch tokens after its final LayerNorm (DINOv3: CLS and 4 registers dropped;
         I-JEPA has neither), standardized per channel with stats from val[0:n]
  flux : B x 196 x 128,  posterior mean 32 x 28 x 28 -> 2x2 patchify 128 x 14 x 14 -> the VAE's BatchNorm running stats
Cell (i, j) of both grids covers pixels [16i, 16i+16) x [16j, 16j+16).
"""
import io
import random
import signal
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, "/data/datasets/imagenet/src")   # the ImageNet loader, kept with the dataset
from imagenet import ROOT, TrainTars, ValSet, make_transform  # noqa: E402

# name -> HF id, token width D, tokens in front of the patches, torch.compile (measured at batch 128, img/s:
# DINOv3 1566 eager -> 2109 compiled; I-JEPA 755 -> 743, so it runs eager)
ENCODERS = {"dino": ("facebook/dinov3-vitl16-pretrain-lvd1689m", 1024, 1 + 4, True),
            "ijepa": ("facebook/ijepa_vitg16_22k", 1408, 0, False)}
FLUX_ID = "black-forest-labs/FLUX.2-dev"
GRID = 14
# Pixel normalization of both encoders' training. I-JEPA's HF preprocessor_config says 0.5 / 0.5, a generic ViT
# default that does not match how it was trained, so the values are written here instead of read from there.
ENC_MEAN, ENC_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEV = "cuda"
TF = make_transform([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])   # Resize(256, bicubic) -> CenterCrop(224) -> [0, 1] RGB

if not sys.argv:            # embedded interpreter: some libraries expect argv[0]
    sys.argv = [""]


# ----------------------------------------------------------------------------- frozen models
class Models:
    def __init__(self, encoder, vae_chunk=64):
        from diffusers import AutoencoderKLFlux2
        from transformers import AutoModel
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        enc_id, d_enc, self.skip, compiled = ENCODERS[str(encoder)]
        self.enc = AutoModel.from_pretrained(enc_id, dtype=torch.bfloat16).to(DEV).eval()
        assert self.enc.config.hidden_size == d_enc and self.enc.config.patch_size == 16
        self.enc_fwd = torch.compile(self.enc) if compiled else self.enc
        self.d_mean = torch.tensor(ENC_MEAN, device=DEV).view(1, 3, 1, 1)
        self.d_std = torch.tensor(ENC_STD, device=DEV).view(1, 3, 1, 1)
        # VAE encoder, measured at batch 128 (img/s): fp32 357 -> bf16 + channels_last + compile 1087 ->
        # max-autotune 1171 (87 s compile); 5e-3 relative difference to the default mode.
        # Every new input shape recompiles, so callers keep batch shapes fixed (VAE chunks are always 64).
        # The decoder (eval images only) runs uncompiled.
        self.vae = AutoencoderKLFlux2.from_pretrained(FLUX_ID, subfolder="vae", torch_dtype=torch.bfloat16)
        self.vae = self.vae.to(DEV).eval().to(memory_format=torch.channels_last)
        self.vae_enc = torch.compile(self.vae.encoder, mode="max-autotune-no-cudagraphs")
        self.bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).float()
        self.bn_std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).float()
        for p in list(self.enc.parameters()) + list(self.vae.parameters()):
            p.requires_grad_(False)
        self.chunk = vae_chunk
        self.enc_mu = torch.zeros(d_enc, device=DEV)
        self.enc_sd = torch.ones(d_enc, device=DEV)

    # --- encoders ---------------------------------------------------------------------------
    def _vae_mean(self, x):
        h = self.vae_enc(x.to(torch.bfloat16).contiguous(memory_format=torch.channels_last))
        if self.vae.quant_conv is not None:
            h = self.vae.quant_conv(h)
        return h[:, : h.shape[1] // 2]                                   # posterior mean = latent_dist.mode()

    @torch.inference_mode()
    def enc_raw(self, x01):
        xd = ((x01 - self.d_mean) / self.d_std).to(torch.bfloat16)
        return self.enc_fwd(pixel_values=xd).last_hidden_state[:, self.skip:].float()       # B x 196 x D

    @torch.inference_mode()
    def flux(self, x01):
        lat = torch.cat([self._vae_mean(c * 2 - 1) for c in x01.split(self.chunk)]).float()   # B x 32 x 28 x 28
        B, C, H, W = lat.shape
        lat = lat.view(B, C, H // 2, 2, W // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(B, C * 4, H // 2, W // 2)
        lat = (lat - self.bn_mean) / self.bn_std                                             # B x 128 x 14 x 14
        return lat.flatten(2).transpose(1, 2).contiguous()                                  # B x 196 x 128

    @torch.inference_mode()
    def encode(self, x01):
        """x01: B x 3 x 224 x 224 in [0, 1] (CPU or GPU) -> (encoder tokens standardized, flux), contiguous float32 on GPU.
        Synchronizes, so Julia (on its own CUDA stream) may read the results immediately."""
        x01 = x01.to(DEV, non_blocking=True)
        zd = ((self.enc_raw(x01) - self.enc_mu) / self.enc_sd).contiguous()
        zf = self.flux(x01)
        torch.cuda.synchronize()
        return zd, zf

    @torch.inference_mode()
    def encode_to_host(self, x01, zd_host, zf_host):
        """Encode into caller-owned pinned host buffers (from `host_buffer`, shape >= B x 196 x D), which Julia wraps
        once as Arrays and hands to Reactant. Returns B."""
        zd, zf = self.encode(x01)
        B = zd.shape[0]
        zd_host[:B].copy_(zd, non_blocking=True); zf_host[:B].copy_(zf, non_blocking=True)
        torch.cuda.synchronize()
        return B

    @torch.inference_mode()
    def decode_host(self, a):
        """a: numpy view of a Julia 128 x 196 x B array (Fortran order) -> decoded B x 3 x 224 x 224 in [0, 1]."""
        zf = torch.from_numpy(np.ascontiguousarray(np.asarray(a).T)).to(DEV)          # B x 196 x 128
        return self.decode(zf)

    @torch.inference_mode()
    def set_enc_stats(self, loader):
        s1 = torch.zeros(len(self.enc_mu), dtype=torch.float64, device=DEV); s2 = torch.zeros_like(s1); m = 0
        for x, *_ in loader:
            zd = self.enc_raw(x.to(DEV, non_blocking=True)).double()
            s1 += zd.sum((0, 1)); s2 += (zd * zd).sum((0, 1)); m += zd.shape[0] * zd.shape[1]
        self.enc_mu = (s1 / m).float()
        self.enc_sd = (s2 / m - (s1 / m) ** 2).clamp_min(1e-12).sqrt().float()

    # --- decoder ----------------------------------------------------------------------------
    @torch.inference_mode()
    def decode(self, zf):
        """zf: B x 196 x 128 standardized latent tokens (torch, any device) -> B x 3 x 224 x 224 in [0, 1] on GPU."""
        zf = zf.to(DEV).float()
        B = zf.shape[0]
        lat = zf.transpose(1, 2).reshape(B, 128, GRID, GRID) * self.bn_std + self.bn_mean
        lat = lat.reshape(B, 32, 2, 2, GRID, GRID).permute(0, 1, 4, 2, 5, 3).reshape(B, 32, 2 * GRID, 2 * GRID)
        img = self.vae.decode(lat.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)).sample
        return ((img.float() + 1) / 2).clamp(0, 1)


def host_buffer(*shape):
    """Zero-filled pinned float32 host tensor (row-major `shape`); Julia wraps its memory as an Array."""
    return torch.zeros(*[int(s) for s in shape], dtype=torch.float32).pin_memory()


# ----------------------------------------------------------------------------- images
def load_file(path):
    return TF(Image.open(path).convert("RGB")).unsqueeze(0)


def load_val(i):
    return ValSet(TF)[int(i)][0].unsqueeze(0)


def _worker_init(_):
    """Loader workers started from Julia inherit its signal mask, which blocks SIGINT/SIGTERM/SIGQUIT/SIGUSR1:
    terminate() and Ctrl-C would be no-ops. Unblock them so the workers behave like normal processes."""
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT, signal.SIGTERM, signal.SIGQUIT, signal.SIGUSR1})


def val_loader(start, n, batch=256, workers=16):
    ds = Subset(ValSet(TF), range(int(start), int(start) + int(n)))
    return DataLoader(ds, batch_size=batch, num_workers=workers, pin_memory=False, worker_init_fn=_worker_init)


def val_batch(start, n):
    return torch.stack([ValSet(TF)[i][0] for i in range(int(start), int(start) + int(n))])


class EndlessTrainTars(torch.utils.data.IterableDataset):
    """The 1000 class tars, streamed forever. Every epoch the tar order is reshuffled with Random(seed + epoch) (the
    same permutation in every worker); worker w reads tars w, w+W, w+2W, ... of it. The stream never ends, so the
    DataLoader never has to shut its workers down: with the loader embedded in Julia (PythonCall), dropping a
    finished DataLoader at an epoch boundary deadlocked the first Reactant run at step ~9900."""

    def __init__(self, seed=0):
        self.tars = sorted((ROOT / "ILSVRC2012_img_train").glob("n*.tar"))
        assert len(self.tars) == 1000, len(self.tars)
        self.seed = int(seed)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        w, W = (wi.id, wi.num_workers) if wi else (0, 1)
        epoch = 0
        while True:
            for tp in random.Random(self.seed + epoch).sample(self.tars, len(self.tars))[w::W]:
                with tarfile.open(tp) as tar:
                    for m in tar:
                        if m.isfile():
                            yield TF(Image.open(io.BytesIO(tar.extractfile(m).read())).convert("RGB"))
            epoch += 1


class TrainStream:
    """Endless B x 3 x 224 x 224 batches. A loader batch comes from ONE worker, which reads one class tar at a time,
    so each batch is assembled from `mix` consecutive loader batches = `mix` workers = `mix` classes. (Julia adds a
    shuffle buffer on top.) `close()` terminates the workers without the DataLoader's shutdown handshake."""

    def __init__(self, batch=128, workers=20, seed=0, mix=8):
        assert batch % mix == 0
        self.mix = mix
        dl = DataLoader(EndlessTrainTars(seed), batch_size=batch // mix, num_workers=int(workers), pin_memory=False,
                        prefetch_factor=4, multiprocessing_context="spawn", persistent_workers=False,
                        worker_init_fn=_worker_init)
        self.it = iter(dl)

    def __iter__(self):
        return self

    def __next__(self):
        return torch.cat([next(self.it) for _ in range(self.mix)])

    def close(self):
        # Stop the workers without the DataLoader's shutdown handshake (it can deadlock mid-epoch). First take them
        # off torch's SIGCHLD watch, or their deaths raise "DataLoader worker ... killed" in this process. Then
        # SIGTERM (works because _worker_init unblocks it), and SIGKILL for anything still alive after 5 s.
        it = self.it
        if getattr(it, "_worker_pids_set", False):
            torch.utils.data._utils.signal_handling._remove_worker_pids(id(it))
            it._worker_pids_set = False
        ws = list(getattr(it, "_workers", []))
        for p in ws:
            if p.is_alive():
                p.terminate()
        for p in ws:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join(timeout=5)


def train_stream(batch=128, workers=20, seed=0, mix=8):
    return TrainStream(batch, workers, seed, mix)


def panel(cols):
    """cols: list of B x 3 x H x W tensors in [0, 1] -> one H*B x W*len(cols) x 3 float32 numpy image (rows = images)."""
    rows = [torch.cat([c[i].float().cpu() for c in cols], dim=2) for i in range(cols[0].shape[0])]
    return torch.cat(rows, dim=1).permute(1, 2, 0).contiguous().numpy()


def save_png(arr, path, titles, bar=26):
    """Save a `panel` with a title above each column."""
    path = Path(str(path)); path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray((np.clip(np.asarray(arr), 0, 1) * 255 + 0.5).astype(np.uint8))
    out = Image.new("RGB", (img.width, img.height + bar), "white"); out.paste(img, (0, bar))
    draw, font, w = ImageDraw.Draw(out), ImageFont.load_default(15), img.width // len(titles)
    for k, t in enumerate(titles):
        draw.text((k * w + w // 2, bar // 2), str(t), fill="black", font=font, anchor="mm")
    out.save(path)
    return str(path)

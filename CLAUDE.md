# gh_notebooks

Rick's public portfolio of expository notebooks and studies. Each subproject is a finished snapshot
that shows one piece of work: a clear question, the math, a measured answer, and code that reproduces it.
Active development happens elsewhere (e.g. `~/workspace/...`). Copy work in here only when it is ready to show.

## Rules

- Never `git commit`, `git push` or `git add` unless Rick asks in that turn. No Claude attribution anywhere.
- `resources/` is for inputs a subproject needs (data, images it reads), never generated output.
  Generated results, figures, weights and logs go in `output/` (e.g. `output/{weights,results,logs}/`).
- Subprojects carry the code needed to reproduce the result. Some (e.g. `distillation/segformer`) are the only copy and keep their weights, logs and
  runs in `output/`. Rick decides what gets git-ignored, so don't add ignore rules on your own.
- Each subproject is self-contained: its own `README.md`, `src/`, `.gitignore`, `resources/` only if it has inputs, and its own
  env (`Project.toml` + `Manifest.toml` for Julia, `pyproject.toml` + `uv.lock` for Python). Generated
  files go in `output/`.
- Every new subproject gets an entry in the root `README.md` list and in the table below.
- Build: the root `CMakeLists.txt` (`project(gh_notebooks)`, added by the master CMake in `~/workspace`) lists each
  subproject that has a `CMakeLists.txt`, with `project(gh_notebooks.<path with dots>)` and targets `<project>.<step>`.
  So far `distillation/segformer` and `latent_prediction/flux2`.
- Julia: Unicode math style (`∈` never `in`, Greek / decorated names, `const ∑ = sum`); ASCII for I/O
  names. Deep learning: Lux with Reactant + Enzyme. Python is managed with uv.

## Subprojects

| dir | what |
|---|---|
| `registration_se2/` | Lie group registration in 2D |
| `dm/rl/ddqn/` | Double DQN on Gymnasium control tasks (JAX, Flax, Optax) |
| `imagenet64/` | Models on ImageNet-64 from shared memory-mapped shards: `autoencoder_io` (GPU-bound data loading, Nsight profiling), `classifier` (VGG-style CNN baseline, Lux) |
| `system_identification/coulomb/` | SINDy vs a neural network for identifying Coulomb's law |
| `distillation/segformer/` | **Is I-JEPA or DINOv3 a good foundation for a SegFormer-style segmentation task?** Frozen patch tokens, one linear 1×1 head with exact bilinear upsampling, distilled from SegFormer-B5 (L = α·CE + (1 − α)·τ²·KL), tuned per backbone with Optuna, evaluated on all 500 Cityscapes val frames. DINOv3 0.722 mIoU (93 % of SegFormer's 0.778), I-JEPA 0.419. Julia (Lux, Reactant + Enzyme) with Python only for the teacher (`python/cache.py`) and Optuna. Inputs are external memmapped caches under `/cache/embed/cityscape` and `/cache/tmp/segformer`. Moved here from `~/workspace/distillation/linear_probe` on 2026-12-06; this is now the only copy. `output/weights/` holds the trained heads (`probe_*.jld2`), `output/results/` the final per-class IoU tables, `output/logs/` `optuna.db`, TensorBoard `runs/` and console logs; what gets git-ignored there is still Rick's call |
| `latent_prediction/flux2/` | **How much of the picture is left in DINOv3 and I-JEPA tokens?** A small transformer predicts the FLUX.2 VAE latent of an image from frozen patch tokens (ImageNet, L2 loss); the frozen FLUX.2 decoder shows the result. R² 0.654 from I-JEPA ViT-g/16, 0.637 from DINOv3 ViT-L/16. Julia (Lux, Reactant + Enzyme), with the frozen models in PyTorch through PythonCall. Was `experiments/latent_prediction/rung0` (two copies, `dino` and `ijepa`), merged into one code base with `--encoder` on 2026-12-25. `output/weights/` holds the trained predictors (45 MB each), `output/results/` the R² files and the figure, `output/logs/` TensorBoard and console logs; what gets git-ignored there is Rick's call |
| `other/` | Standalone notes (e.g. `android_imu.ipynb`) |
| `archives/` | Earlier versions, same layout as the root |

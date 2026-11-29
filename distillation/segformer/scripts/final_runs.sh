#!/usr/bin/env zsh
# α = CE weight (new convention). Final 20-epoch runs with the Optuna best params (norm=1), then a BF16 check of the DINOv3 config.
cd "$(dirname "$0")/.." && mkdir -p output/logs
src/probe.jl feat=dino norm=1 epochs=20 η=1.74e-3 λ=3.56e-3 τ=1.05 α=0.9945 2>&1 | tee output/logs/final_dino.log
src/probe.jl feat=jepa norm=1 epochs=20 η=3.73e-3 λ=3.86e-4 τ=1.00 α=0.763 2>&1 | tee output/logs/final_jepa.log
src/probe.jl feat=dino norm=1 epochs=20 η=1.74e-3 λ=3.56e-3 τ=1.05 α=0.9945 precision=bf16 2>&1 | tee output/logs/final_dino_bf16.log
echo "== all done $(date)"

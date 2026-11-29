#!/usr/bin/env -S GLIBC_TUNABLES=glibc.rtld.execstack=2 julia -t 16 --project=@.
# Optuna hyper-parameter search for the linear probe, driven from Julia through PythonCall
# (optuna from this project's uv env, ../.venv), ask-and-tell interface.
#
#   ./sweep.jl feat=dino                      # 40 trials, 10 epochs each
#   ./sweep.jl feat=jepa trials=40 epochs=10
#   key=value args (defaults): feat (dino) trials (40) epochs (10) norm (1) precision (fp32)
#
# Search space: η ∈ [1e-4, 3e-2] log, λ ∈ [1e-6, 1e-2] log (AdamW), τ ∈ [1, 4], α ∈ [0, 1] (α = CE weight, L = α·L₁ + (1−α)·L₂).
# Studies "<feat>_norm" in optuna.db predate the α flip (their α = KL weight); new sweeps go to "<feat>_norm_alphaCE".
# Objective: val mIoU (maximize), evaluated every 2 epochs and reported to a MedianPruner.
# Study: output/logs/optuna.db (SQLite), name "<feat>[_norm][_bf16]"; resumable (load_if_exists).
# TensorBoard: one run per trial under output/logs/runs/sweep_<study>/t<NNN>. Per-trial table: output/logs/sweep_<study>.tsv.
# Progress: outer bar over trials (best so far), inner bar per trial (epoch, loss, val mIoU).

# PythonCall → this project's uv env (../.venv, `uv sync`), not a CondaPkg-managed Python.
ENV["JULIA_CONDAPKG_BACKEND"] = "Null"
ENV["JULIA_PYTHONCALL_EXE"] = joinpath(dirname(@__DIR__), ".venv", "bin", "python")
include(joinpath(@__DIR__, "probe.jl"))
using PythonCall
const optuna = pyimport("optuna")

function sweep()
    kv = Dict(Pair(split(a, '='; limit = 2)...) for a ∈ ARGS)
    e(k, d) = get(kv, k, d)
    feat = e("feat", "dino"); ntrials = parse(Int, e("trials", "40")); epochs = parse(Int, e("epochs", "10"))
    norm = e("norm", "1") == "1"; precision = e("precision", "fp32")
    study_name = feat * (norm ? "_norm" : "") * (precision == "bf16" ? "_bf16" : "") * "_alphaCE"
    mkpath(LOGS)
    study = optuna.create_study(; study_name, direction = "maximize", load_if_exists = true,
        storage = "sqlite:///" * joinpath(LOGS, "optuna.db"),
        sampler = optuna.samplers.TPESampler(; seed = 0, n_startup_trials = 8),
        pruner = optuna.pruners.MedianPruner(; n_startup_trials = 5, n_warmup_steps = 2))
    data = load_data(feat)
    @info "sweep" study_name ntrials epochs

    outer = Progress(ntrials; desc = rpad(study_name, 12), dt = 0.5, barlen = 30, color = :green)
    last = "–"
    for _ ∈ 1:ntrials
        trial = study.ask()
        η = pyconvert(Float32, trial.suggest_float("η", 1e-4, 3e-2; log = true))
        λ = pyconvert(Float32, trial.suggest_float("λ", 1e-6, 1e-2; log = true))
        τ = pyconvert(Float32, trial.suggest_float("τ", 1.0, 4.0))
        α = pyconvert(Float32, trial.suggest_float("α", 0.0, 1.0))
        n = pyconvert(Int, trial.number)
        cfg = Config(; feat, epochs, η, λ, τ, α, norm, precision, eval_every = 2)
        report(ep, m) = (trial.report(m, ep); pytruth(trial.should_prune()))
        r = train(cfg, data; name = "sweep_$study_name/t" * lpad(n, 3, '0'), report, verbose = false, offset = 1)
        if r.pruned
            study.tell(trial; state = optuna.trial.TrialState.PRUNED)
        else
            study.tell(trial, r.miou)
        end
        open(joinpath(LOGS, "sweep_$study_name.tsv"), "a") do io
            @printf(io, "%d\t%.4e\t%.4e\t%.4f\t%.4f\t%.4f\t%s\n", n, η, λ, τ, α, r.miou, r.pruned ? "pruned" : "complete")
        end
        last = @sprintf("t%d  η %.2e  λ %.2e  τ %.2f  α %.2f  →  %.4f%s", n, η, λ, τ, α, r.miou, r.pruned ? " (pruned)" : "")
        next!(outer; showvalues = [(:last, last), (:best, @sprintf("%.4f  %s", pyconvert(Float64, study.best_value),
                                                                  pyconvert(Dict{String,Float64}, study.best_params)))])
        GC.gc()
    end
    bp = pyconvert(Dict{String,Float64}, study.best_params)
    @printf("best %s: mIoU %.4f  %s\n", study_name, pyconvert(Float64, study.best_value), bp)
end

sweep()

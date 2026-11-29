#!/usr/bin/env -S GLIBC_TUNABLES=glibc.rtld.execstack=2 julia -t 16 --project=@.
# Linear probe: frozen ViT patch tokens (stride 16, 32×64 grid) → 1×1 conv → 19 classes,
# bilinear ×4 to the SegFormer-B5 logit grid (128×256, align_corners=false).
# Loss L = α·L₁ + (1 − α)·L₂,  L₁ = CE(S, gtFine trainId, ignore 255),  L₂ = τ²·KL(softmax(T/τ) ‖ softmax(S/τ)).
# (Convention since 2026-12-06: α weights CE. Before that α weighted KL; see README.)
#
#   ./probe.jl feat=dino           # DINOv3 ViT-L/16, 1024-d
#   ./probe.jl feat=jepa norm=1 τ=2 α=0.5 η=1e-3 λ=1e-4
#   key=value args (defaults): feat (dino|jepa) epochs (20) batch (25) η lr (1e-3) λ AdamW decay (0)
#        τ KD temperature (2) α CE weight L₁ (0.5) norm (0|1) precision (fp32|bf16) tag (run-name suffix)
#
# Included by sweep.jl (Optuna); `main()` runs only when this file is the script.
#
# Bilinear upsampling is linear, so Dense first (19 channels), then two fixed interpolation
# matmuls A_W (256×64) and A_H (128×32): Y[w′,h′,c,n] = Σ A_W[w′,w] A_H[h′,h] Z[c,w,h,n].
# Cached .npy are C-order; NpyMmap reverses dims: patches (C,64,32,N), logits (256,128,19,N),
# gt (1024,512,N) → gt[2:4:end, 2:4:end] is the 256×128 nearest subsample.
#
# NORM=1 standardizes each token dim with train-set mean/std (estimated on 256 frames), applied
# inside the compiled step: x̃ = (x − μ) ⊘ σ. τ, α are data arguments, so a new value never recompiles.

ENV["XLA_REACTANT_GPU_PREALLOCATE"] = "false"

using Lux, Reactant, Enzyme, Optimisers, Random, Statistics, Printf, Mmap, Dates
using TensorBoardLogger, ProgressMeter, JLD2
include(joinpath(@__DIR__, "NpyMmap.jl")); using .NpyMmap

const ROOT    = "/data/embed/cityscape"
const NC      = 19
const OUT     = joinpath(dirname(@__DIR__), "output")
const WEIGHTS = joinpath(OUT, "weights")                   # probe_<tag>.jld2
const RESULTS = joinpath(OUT, "results")                   # val_iou_<tag>.tsv
const LOGS    = joinpath(OUT, "logs")                      # optuna.db, *.log, sweep_<study>.tsv
const RUNS    = joinpath(LOGS, "runs")                     # TensorBoard logdir
const CLASSES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
                 "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
                 "motorcycle", "bicycle"]
const FEATF   = Dict("dino" => "dino/dinov3-vitl16-pretrain-lvd1689m/%s.patch.npy",
                     "jepa" => "jepa/ijepa_vitg16_22k/%s.tokens.npy")
const BF16    = Core.BFloat16

Base.@kwdef struct Config
    feat::String      = "dino"
    epochs::Int       = 20
    batch::Int        = 25          # 2975 = 25·119, 500 = 25·20
    η::Float32        = 1f-3        # learning rate
    λ::Float32        = 0f0         # AdamW weight decay (0 → Adam)
    τ::Float32        = 2f0         # KD temperature
    α::Float32        = 0.5f0       # weight of L₁ = CE; L₂ = τ²KL gets 1 − α
    norm::Bool        = false
    precision::String = "fp32"
    eval_every::Int   = 5
end

feat_path(feat, split) = joinpath(ROOT, Printf.format(Printf.Format(FEATF[feat]), split))
logit_path(split)      = "/data/tmp/cityscape/segformer/$split.logits.npy"   # made by python/cache.py
gt_path(split)         = joinpath(ROOT, split, "gt_trainid.npy")

struct Data
    Xtr; Ltr; Gtr; Xva; Lva; Gva
    μ::Vector{Float32}; σ::Vector{Float32}
end

"Memmap one feature set; per-dim mean/std over the tokens of 256 evenly spaced train frames."
function load_data(feat)
    Xtr = npy_mmap(feat_path(feat, "train"))
    D = size(Xtr, 1); idx = round.(Int, range(1, size(Xtr, 4); length = 256))
    s1 = zeros(Float64, D); s2 = zeros(Float64, D); n = 0
    for i ∈ idx
        a = Float64.(reshape(view(Xtr, :, :, :, i), D, :))
        s1 .+= vec(sum(a; dims = 2)); s2 .+= vec(sum(abs2, a; dims = 2)); n += size(a, 2)
    end
    μ = s1 ./ n; σ = sqrt.(max.(s2 ./ n .- μ .^ 2, 1e-12))
    Data(Xtr, npy_mmap(logit_path("train")), npy_mmap(gt_path("train")),
         npy_mmap(feat_path(feat, "val")), npy_mmap(logit_path("val")), npy_mmap(gt_path("val")),
         Float32.(μ), Float32.(σ))
end

"PyTorch bilinear, align_corners=false: out = A * in along one axis."
function interp_matrix(m::Int, n::Int)
    A = zeros(Float32, m, n); s = n / m
    for i ∈ 1:m
        x = clamp((i - 0.5) * s - 0.5, 0, n - 1)
        i0 = floor(Int, x); i1 = min(i0 + 1, n - 1); w = Float32(x - i0)
        A[i, i0+1] += 1 - w; A[i, i1+1] += w
    end
    A
end

# z: (19, 64, 32, B) → (256, 128, 19, B)
function upsample(z, AW, AH)
    B = size(z, 4)
    a = reshape(permutedims(z, (2, 3, 1, 4)), 64, :)             # (64, 32·19·B)
    a = permutedims(reshape(AW * a, 256, 32, :), (2, 1, 3))      # (32, 256, 19B)
    a = reshape(AH * reshape(a, 32, :), 128, 256, NC, B)         # (128, 256, 19, B)
    permutedims(a, (2, 1, 3, 4))
end

# Inside the trace an array's eltype is TracedRNumber{Float32}, so Lux.bf16 would do nothing.
to_bf16(t) = Lux.fmap(a -> a isa Reactant.TracedRArray{Float32} ? BF16.(a) : a, t)

# `aux` = (AW, AH, μ, σ) device constants. Returns FP32 logits (256,128,19,B).
function forward_fp32(model, ps, st, x, aux)
    AW, AH, μ, σ = aux
    z, st1 = model((x .- μ) ./ σ, ps, st)
    upsample(z .* 1f0, AW, AH), st1
end
function forward_bf16(model, ps, st, x, aux)
    AW, AH, μ, σ = aux
    z, st1 = model(BF16.((x .- μ) ./ σ), to_bf16(ps), st)        # BF16 matmul, FP32 master weights
    upsample(z .* 1f0, AW, AH), st1                               # back to FP32 before softmax
end

function make_objective(fwd)
    function objective(model, ps, st, (x, T, gt, cls, aux, τ, α))
        y, st1 = fwd(model, ps, st, x, aux)                       # (256,128,19,B) FP32
        npix = Float32(size(y, 1) * size(y, 2) * size(y, 4))
        lt  = T ./ τ
        q   = softmax(lt; dims = 3)
        kl  = τ^2 * sum(q .* (logsoftmax(lt; dims = 3) .- logsoftmax(y ./ τ; dims = 3))) / npix
        oh  = Float32.(gt .== cls)                                # 255 matches no class
        ce  = -sum(oh .* logsoftmax(y; dims = 3)) / max(sum(oh), 1f0)
        L₁, L₂ = ce, kl                                           # kl already carries τ²
        α * L₁ + (1 - α) * L₂, st1, (; kl, ce)
    end
end

function fill_batch!(xb, Tb, gb, X, L, G, idx)
    Threads.@threads for k ∈ eachindex(idx)
        i = idx[k]
        @views xb[:, :, :, k] .= X[:, :, :, i]
        @views Tb[:, :, :, k] .= L[:, :, :, i]
        @views gb[:, :, 1, k] .= G[2:4:end, 2:4:end, i]
    end
end

"Confusion matrix (gt × pred) from WHCN logits and (256,128,1,B) gt."
function confusion!(C, y, gb)
    @inbounds for n ∈ axes(y, 4), h ∈ axes(y, 2), w ∈ axes(y, 1)
        g = gb[w, h, 1, n]; g == 255f0 && continue
        best = 1; bv = y[w, h, 1, n]
        for c ∈ 2:NC
            v = y[w, h, c, n]; v > bv && (bv = v; best = c)
        end
        C[Int(g)+1, best] += 1
    end
    C
end

iou(C) = [C[c, c] / (sum(C[c, :]) + sum(C[:, c]) - C[c, c]) for c ∈ 1:NC]
pixacc(C) = sum(C[c, c] for c ∈ 1:NC) / sum(C)

"""
Train one probe. `report(epoch, miou) -> Bool` is called after each evaluation; returning true
stops the run (Optuna pruning). Returns (; miou, best_miou, Cp, Ct, pruned, W, b, μ, σ):
the probe is logits = W·((f − μ) ⊘ σ) + b, then bilinear ×4.
"""
function train(cfg::Config, data::Data; name = "probe", report = (ep, m) -> false, verbose = true, offset = 0)
    (; Xtr, Ltr, Gtr, Xva, Lva, Gva) = data
    D = size(Xtr, 1); Ntr = size(Xtr, 4); Nva = size(Xva, 4); B = cfg.batch
    dev = reactant_device()
    μ, σ = cfg.norm ? (data.μ, data.σ) : (zeros(Float32, D), ones(Float32, D))
    aux = (dev(interp_matrix(256, 64)), dev(interp_matrix(128, 32)), dev(μ), dev(σ))
    cls = dev(reshape(Float32.(0:NC-1), 1, 1, NC, 1))
    τ, α = ConcreteRNumber(cfg.τ), ConcreteRNumber(cfg.α)
    fwd = cfg.precision == "bf16" ? forward_bf16 : forward_fp32
    objective = make_objective(fwd)

    model = Dense(D => NC)                                        # the 1×1 conv
    rng = Random.default_rng(); Random.seed!(rng, 0)
    ps, st = Lux.setup(rng, model) |> dev
    opt = cfg.λ > 0 ? Optimisers.AdamW(cfg.η, (0.9f0, 0.999f0), cfg.λ) : Optimisers.Adam(cfg.η)
    ts = Training.TrainState(model, ps, st, opt)

    # Reactant cannot convert a traced Float16, so the fp16 memmaps are widened on the host.
    xb = Array{Float32}(undef, D, 64, 32, B); Tb = Array{Float32}(undef, 256, 128, NC, B)
    gb = Array{Float32}(undef, 256, 128, 1, B)
    tb = TBLogger(joinpath(RUNS, name), tb_overwrite)
    for (k, v) ∈ pairs((; cfg.η, cfg.λ, cfg.τ, cfg.α, norm = Float32(cfg.norm)))
        log_value(tb, "hparams/$k", v; step = 0)
    end

    fwd_c = @compile fwd(model, ts.parameters, Lux.testmode(ts.states), dev(xb), aux)
    function evaluate()
        Cp = zeros(Int, NC, NC); Ct = zeros(Int, NC, NC); Ca = zeros(Int, NC, NC)
        for i ∈ 1:B:Nva
            fill_batch!(xb, Tb, gb, Xva, Lva, Gva, i:i+B-1)
            y = Array(first(fwd_c(model, ts.parameters, Lux.testmode(ts.states), dev(xb), aux)))
            confusion!(Cp, y, gb); confusion!(Ct, Tb, gb)
            tg = Float32[argmax(@view Tb[w, h, :, n]) - 1 for w ∈ 1:256, h ∈ 1:128, _ ∈ 1:1, n ∈ 1:B]
            confusion!(Ca, y, tg)                                 # probe vs teacher argmax
        end
        Cp, Ct, Ca
    end

    t0 = time(); step = 0; best = 0.0; Cp = Ct = nothing; miou = 0.0; pruned = false
    nbatch = Ntr ÷ B; val = "–"
    bar = Progress(cfg.epochs * nbatch; desc = rpad(name, 12), offset, dt = 0.5, barlen = 30, color = :cyan)
    for ep ∈ 1:cfg.epochs
        perm = randperm(rng, Ntr); s_l = 0.0; s_kl = 0.0; s_ce = 0.0; nb = 0; te = time()
        for b ∈ 1:(Ntr ÷ B)
            fill_batch!(xb, Tb, gb, Xtr, Ltr, Gtr, @view perm[(b-1)*B+1:b*B])
            _, ℓ, stats, ts = Training.single_train_step!(AutoEnzyme(), objective,
                (dev(xb), dev(Tb), dev(gb), cls, aux, τ, α), ts)
            step == 0 && verbose && @info "first step (incl. compile)" seconds = round(time() - t0; digits = 1)
            ℓ, kl, ce = Float32(ℓ), Float32(stats.kl), Float32(stats.ce)
            s_l += ℓ; s_kl += kl; s_ce += ce; nb += 1; step += 1
            log_value(tb, "train/loss", ℓ; step); log_value(tb, "train/kl", kl; step); log_value(tb, "train/ce", ce; step)
            step % 20 == 0 && GC.gc(false)
            next!(bar; showvalues = [(:epoch, "$ep/$(cfg.epochs)"), (:loss, @sprintf("%.4f  (kl %.4f  ce %.4f)", ℓ, kl, ce)),
                                     (Symbol("val mIoU"), val)])
        end
        log_value(tb, "train/epoch_s", time() - te; step)
        if ep % cfg.eval_every == 0 || ep == cfg.epochs
            Cp, Ct, Ca = evaluate()
            miou = mean(iou(Cp)); best = max(best, miou)
            log_value(tb, "val/miou", miou; step); log_value(tb, "val/pixacc", pixacc(Cp); step)
            log_value(tb, "val/miou_vs_teacher", mean(iou(Ca)); step)
            for (c, v) ∈ zip(CLASSES, iou(Cp)); log_value(tb, "val_iou/$c", v; step); end
            val = @sprintf("%.4f @ ep %d  (best %.4f, vs teacher-argmax %.4f, teacher %.4f)",
                           miou, ep, best, mean(iou(Ca)), mean(iou(Ct)))
            if report(ep, miou)
                pruned = true; break
            end
        end
    end
    finish!(bar); close(tb)
    verbose && @printf("val mIoU %.4f  pixacc %.4f  teacher %.4f  (%.1f min)\n", miou, pixacc(Cp), mean(iou(Ct)), (time() - t0) / 60)
    W, b = Array(ts.parameters.weight), Array(ts.parameters.bias)   # (19, D), (19,) on the host
    (; miou, best_miou = best, Cp, Ct, pruned, W, b, μ, σ)
end

function write_iou(path, Cp, Ct)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "class\tprobe\tteacher")
        for (c, a, b) ∈ zip(CLASSES, iou(Cp), iou(Ct)); @printf(io, "%s\t%.4f\t%.4f\n", c, a, b); end
        @printf(io, "mIoU\t%.4f\t%.4f\n", mean(iou(Cp)), mean(iou(Ct)))
        @printf(io, "pixacc\t%.4f\t%.4f\n", pixacc(Cp), pixacc(Ct))
    end
end

function main()
    kv = Dict(Pair(split(a, '='; limit = 2)...) for a ∈ ARGS)
    e(k, d) = get(kv, k, d)
    known = ("feat", "epochs", "batch", "η", "λ", "τ", "α", "norm", "precision", "tag")
    bad = setdiff(keys(kv), known); isempty(bad) || error("unknown args $bad; use key=value with keys $known")
    cfg = Config(; feat = e("feat", "dino"), epochs = parse(Int, e("epochs", "20")),
                 batch = parse(Int, e("batch", "25")), η = parse(Float32, e("η", "1e-3")),
                 λ = parse(Float32, e("λ", "0")), τ = parse(Float32, e("τ", "2")),
                 α = parse(Float32, e("α", "0.5")), norm = e("norm", "0") == "1",
                 precision = e("precision", "fp32"))
    tag = cfg.feat * (cfg.norm ? "_norm" : "") * (cfg.precision == "bf16" ? "_bf16" : "") * e("tag", "")
    @info "config" cfg tag
    r = train(cfg, load_data(cfg.feat); name = "$(tag)_" * Dates.format(now(), "mmdd-HHMMSS"))
    cfg.epochs ≥ 10 || return r                     # short smoke runs never overwrite results / weights
    mkpath(RESULTS); mkpath(WEIGHTS)
    write_iou(joinpath(RESULTS, "val_iou_$tag.tsv"), r.Cp, r.Ct)
    jldsave(joinpath(WEIGHTS, "probe_$tag.jld2"); r.W, r.b, r.μ, r.σ, cfg.feat, cfg.η, cfg.λ, cfg.τ, cfg.α,
            cfg.norm, cfg.epochs, cfg.precision, miou = r.miou)
    r
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()

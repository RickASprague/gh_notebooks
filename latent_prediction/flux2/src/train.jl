#!/usr/bin/env -S JULIA_NUM_THREADS=1 GLIBC_TUNABLES=glibc.rtld.execstack=2 julia --project=@script
#=
Train the predictor Ẑ_flux = g_φ(Z_enc) on ImageNet train, one Julia process. From the project directory:

    src/train.jl --encoder dino                 # 20 000 steps × 128, BF16 → output/weights/dino.jls, output/logs/dino/
    src/train.jl --encoder ijepa
    src/train.jl --encoder dino --resume 1      # continue an interrupted run from its checkpoint
    src/train.jl --encoder dino --depth 0       # per-token linear baseline → dino_d0
    src/train.jl --encoder dino --steps 200 --eval-every 100 --n-eval 512 --n-stats 512 --tag check     # short check

The frozen encoder and the FLUX.2 VAE run in PyTorch (PythonCall); their outputs land in pinned host buffers. The
predictor trains under Reactant (whole step compiled to XLA) with Enzyme AD, in BF16 mixed precision by default: FP32
master weights and Adam moments, the forward/backward on BF16 casts made inside the compiled objective, the loss in
FP32. (`Lux.bf16` would pass traced arrays through unchanged, so `to_bf16` matches `TracedRArray{Float32}`.)

TensorBoard (uv run tensorboard --logdir output/logs): train/eval scalars, GPU memory, the R² map per grid cell, the R²
histogram over the 128 latent channels, and decoded images input | D(Z_flux) | D(Ẑ_flux) for fixed val images.

The shebang carries only what must exist before the process starts (glibc reads GLIBC_TUNABLES at startup; Julia reads
JULIA_NUM_THREADS); Linux truncates a shebang line at 255 characters. Everything else is set below.
=#
ENV["HF_HOME"] = "/cache/hf"; ENV["HF_HUB_OFFLINE"] = "1"
ENV["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
ENV["XLA_REACTANT_GPU_PREALLOCATE"] = "false"                          # XLA grows its pool; torch shares the GPU
include(joinpath(@__DIR__, "FluxLatent.jl"))
using .FluxLatent, Lux, Optimisers, Reactant, Enzyme, PythonCall, Random, Statistics, Printf, TensorBoardLogger
using MLDataDevices: with_track_numbers

const BF16 = Core.BFloat16

const ROOT = dirname(@__DIR__)
const DEFAULTS = Dict("encoder" => "dino", "steps" => 20_000, "batch" => 128, "lr" => 5e-4, "wd" => 0.05, "warmup" => 1000,
    "width" => 384, "depth" => 6, "heads" => 6, "buffer" => 8192, "workers" => 20, "n-stats" => 4096,
    "n-eval" => 5120, "eval-chunk" => 256, "eval-every" => 1000, "n-show" => 8, "seed" => 0, "tag" => "",
    "precision" => "bf16", "resume" => 0, "rewarm" => 200, "gc-every" => 25)

function parse_args(a)
    o = Dict{String,Any}(DEFAULTS)
    for i ∈ 1:2:length(a)
        k = a[i][3:end]; haskey(DEFAULTS, k) || error("unknown option $(a[i])")
        o[k] = DEFAULTS[k] isa String ? a[i+1] : parse(typeof(DEFAULTS[k]), a[i+1])
    end
    o
end

# ----------------------------------------------------------------------------- compiled pieces
to_bf16(t) = Lux.fmap(a -> a isa Reactant.TracedRArray{Float32} ? BF16.(a) : a, t)

# The model's output is a ReshapedArray over a traced array (Dense on a 3-D input), and Reactant cannot broadcast
# a type conversion `Float32.(…)` over that wrapper. `.* 1f0` promotes BF16 → FP32 as an ordinary traced op.
to_f32(a) = a .* 1f0

obj_fp32(model, ps, st, (x, y)) = (mean(abs2, first(model(x, ps, st)) .- y), st, (;))
function obj_bf16(model, ps, st, (x, y))
    yhat, _ = model(BF16.(x), to_bf16(ps), to_bf16(st))
    return mean(abs2, to_f32(yhat) .- y), st, (;)
end
fwd_fp32(model, x, ps, st) = first(model(x, ps, st))
fwd_bf16(model, x, ps, st) = to_f32(first(model(BF16.(x), to_bf16(ps), to_bf16(st))))

"Draw slots `idx` of the shuffle buffer and refill them with the new batch (one compiled call)."
function draw_replace!(Xb, Yb, idx, xn, yn)
    xs = Xb[:, :, idx]; ys = Yb[:, :, idx]
    Xb[:, :, idx] = xn; Yb[:, :, idx] = yn
    return xs, ys
end

# Lux's adjust! fails on Reactant OptimiserChain states (get_device(chain) = nothing), so the learning rate is set
# by rebuilding AdamW in each leaf with a new ConcreteRNumber of the same type: no recompilation.
set_eta!(x, η) = x
set_eta!(t::Union{NamedTuple,Tuple}, η) = (foreach(v -> set_eta!(v, η), t); t)
function set_eta!(leaf::Optimisers.Leaf, η)
    r = leaf.rule; ch = r.opt; aw = ch.opts[2].opt
    leaf.rule = typeof(r)(OptimiserChain((ch.opts[1], typeof(ch.opts[2])(AdamW(η, aw.beta, aw.lambda, aw.epsilon, aw.couple)))))
    leaf
end

"Copy saved optimizer moments (the CPU tree of Leaf states from `save_ckpt`) into a fresh Reactant optimizer state."
copy_moments!(dst, src, dev) = nothing
copy_moments!(dst::Union{NamedTuple,Tuple}, src, dev) = foreach((d, s) -> copy_moments!(d, s, dev), dst, src)
copy_moments!(dst::Optimisers.Leaf, src, dev) = (dst.state = dev(src); nothing)

"Device-wide used GiB (from torch's cudaMemGetInfo) and torch's own reserved GiB."
function gpu_mem(torch)
    fr = torch.cuda.mem_get_info(); g = 2.0^30
    used = (pyconvert(Int, fr[1]) - pyconvert(Int, fr[0])) / g
    (device_used = used, torch_reserved = pyconvert(Int, torch.cuda.memory_reserved()) / g)
end

"Last step recorded in log.csv (for checkpoints that predate step-in-checkpoint)."
function last_logged_step(csvpath)
    rows = filter(l -> !isempty(l) && isdigit(l[1]), readlines(csvpath))
    parse(Int, split(rows[end], ',')[1])
end

# ----------------------------------------------------------------------------- main
function main(args)
    o = parse_args(args)
    o["precision"] ∈ ("bf16", "fp32") || error("--precision must be bf16 or fp32")
    bf = o["precision"] == "bf16"
    Random.seed!(o["seed"])
    haskey(D_ENC, o["encoder"]) || error("--encoder must be dino or ijepa")
    d_enc = D_ENC[o["encoder"]]
    name = o["encoder"] * (o["depth"] != 6 ? "_d$(o["depth"])" : "") * (bf ? "" : "_fp32") * (o["tag"] == "" ? "" : "_$(o["tag"])")
    out = joinpath(ROOT, "output", "logs", name); mkpath(out); foreach(d -> mkpath(joinpath(ROOT, "output", d)), ("weights", "results"))
    ckpath, csvpath = joinpath(ROOT, "output", "weights", name * ".jls"), joinpath(out, "log.csv")
    resume = o["resume"] != 0
    py = FluxLatent.Py_[]; torch = pyimport("torch"); torch.zeros(1; device = "cuda")
    B, S, C, NE = o["batch"], o["buffer"], o["eval-chunk"], o["n-eval"]
    NE % C == 0 && S % B == 0 || error("n-eval must be a multiple of eval-chunk and buffer a multiple of batch")
    Reactant.set_default_backend("gpu"); rdev = reactant_device(); rdev_tn = with_track_numbers(rdev, AbstractFloat)
    arch = (d_in = d_enc, d_out = D_FLUX, width = o["width"], depth = o["depth"], heads = o["heads"])
    model = Predictor(; arch...)

    # --- frozen encoders, encoder stats
    m = load_models(o["encoder"])
    local ck
    if resume
        ck = load_ckpt(ckpath)
        ck.meta.arch == arch || error("checkpoint arch $(ck.meta.arch) ≠ requested $(arch)")
        # the predictor was trained on encoder tokens standardized with the checkpoint's stats: reuse them exactly
        m.enc_mu = torch.tensor(ck.enc_mu, device = "cuda"); m.enc_sd = torch.tensor(ck.enc_sd, device = "cuda")
    else
        m.set_enc_stats(py.val_loader(0, o["n-stats"]))                # encoder channel stats from val[0:n]
    end
    enc_mu, enc_sd = pyconvert(Array, m.enc_mu.cpu().numpy()), pyconvert(Array, m.enc_sd.cpu().numpy())

    # --- eval set val[10000 : 10000+NE], encoded once; kept as fixed-size device chunks for the compiled forward
    th_d, h_d = host_buffer(d_enc, GRID^2, C); th_f, h_f = host_buffer(D_FLUX, GRID^2, C)
    Xe_dev = Any[]; Ye = Array{Float32}(undef, D_FLUX, GRID^2, NE)
    for (k, b) ∈ enumerate(py.val_loader(10_000, NE, C))
        n = pyconvert(Int, m.encode_to_host(b[0], th_d, th_f)); n == C || error("short eval batch")
        push!(Xe_dev, rdev(copy(h_d))); Ye[:, :, (k-1)*C+1:k*C] .= h_f
    end
    xshow = py.val_batch(10_000, o["n-show"])                          # the first n-show eval images
    rec_show = m.decode_host(Ye[:, :, 1:o["n-show"]])       # D(Z_flux): the VAE's own reconstruction

    # --- optimizer state, parameters (fresh or resumed)
    opt = OptimiserChain(ClipNorm(1f0), AdamW(Float32(o["lr"]), (0.9f0, 0.95f0), Float32(o["wd"])))
    step0, fresh_opt = 0, true
    if resume
        ps, st = ck.ps, ck.st
        step0 = something(ck.step, last_logged_step(csvpath))
    else
        ps, st = Lux.setup(Xoshiro(o["seed"]), model)
    end
    ts = Training.TrainState(model, rdev(ps), rdev(st), opt)
    if resume && ck.opt_state !== nothing
        copy_moments!(ts.optimizer_state, ck.opt_state, rdev_tn); fresh_opt = false
    end
    nparams = Lux.parameterlength(ps)
    lr_at(s) = o["lr"] * min(1, s / o["warmup"]) * 0.5 * (1 + cos(π * min(s, o["steps"]) / o["steps"])) *
               (resume && fresh_opt ? min(1, (s - step0) / o["rewarm"]) : 1)
    # plain Julia strings: a Py object in a checkpoint is a dangling pointer in the next process
    meta = (arch = arch, args = o, params = nparams, encoder = pyconvert(String, py.ENCODERS[o["encoder"]][0]), flux = pyconvert(String, py.FLUX_ID))
    obj = bf ? obj_bf16 : obj_fp32

    # --- logging
    if !resume
        # fresh run dir
        for f ∈ readdir(out); rm(joinpath(out, f); recursive = true); end
    end
    lg = TBLogger(out, tb_append)
    csv = open(csvpath, resume ? "a" : "w")
    resume || println(csv, "step,train_loss,r2_mean,r2_pooled,cos,img_per_s,lr,device_used_gib,torch_reserved_gib")
    resume || log_text(lg, "config", "```\n$(meta)\n```"; step = 0)
    @printf("%s → FLUX.2 latent (%s, Reactant + Enzyme): %d → %d, predictor %.2fM params → %s%s\n", o["encoder"], o["precision"], d_enc,
            D_FLUX, nparams / 1e6, out, resume ? "  (resumed at step $(step0)$(fresh_opt ? ", fresh Adam moments, lr re-warmed over $(o["rewarm"]) steps" : ", Adam moments restored"))" : "")
    flush(stdout)

    # --- compiled evaluation forward pass
    t0 = time()
    fwd = @compile (bf ? fwd_bf16 : fwd_fp32)(model, Xe_dev[1], ts.parameters, Lux.testmode(ts.states))
    @printf("compiled eval forward: %.0f s\n", time() - t0); flush(stdout)

    function evaluate(step, ema, ips; log = true)
        stt = Lux.testmode(ts.states)
        Yhat = Array{Float32}(undef, D_FLUX, GRID^2, NE)
        for (k, xc) ∈ enumerate(Xe_dev)
            Yhat[:, :, (k-1)*C+1:k*C] .= Array(fwd(model, xc, ts.parameters, stt))
        end
        r = r2_metrics(Yhat, Ye)
        mem = gpu_mem(torch)
        @printf("step %6d/%d  loss %.4f  r2_mean %+.4f  r2_pooled %+.4f  cos %.4f  %4.0f img/s  gpu %.1f GiB (torch %.1f)%s\n",
                step, o["steps"], ema, r.r2_mean, r.r2_pooled, r.cos, ips, mem.device_used, mem.torch_reserved,
                log ? "" : "  (resume check, not logged)"); flush(stdout)
        if log
            log_value(lg, "eval/r2_mean", r.r2_mean; step = step); log_value(lg, "eval/r2_pooled", r.r2_pooled; step = step)
            log_value(lg, "eval/cos", r.cos; step = step)
            log_histogram(lg, "eval/r2_channel", r.r2_channel; step = step)
            log_image(lg, "eval/r2_cell", repeat(clamp.(Float32.(r.r2_cell), 0f0, 1f0), inner = (16, 16)), HW; step = step)
            pred = m.decode_host(Yhat[:, :, 1:o["n-show"]])
            img = pyconvert(Array{Float32,3}, py.panel(pylist([xshow, rec_show, pred])))
            log_image(lg, "decode/input|D(Z_flux)|D(Zhat_flux)", img, HWC; step = step)
            PythonCall.pydel!(pred)
            println(csv, join((step, ema, r.r2_mean, r.r2_pooled, r.cos, round(ips), lr_at(step),
                               round(mem.device_used; digits = 2), round(mem.torch_reserved; digits = 2)), ",")); flush(csv)
            # the optimizer moments (2/3 of the file) are only for resuming, so the final checkpoint leaves them out
            save_ckpt(ckpath, ts.parameters, ts.states, meta, enc_mu, enc_sd; step = step,
                      opt_state = step == o["steps"] ? nothing : ts.optimizer_state)
        end
        GC.gc(true)                                                    # release finalized device buffers
        r
    end
    evaluate(step0, NaN, 0.0; log = !resume)                           # on resume: confirm the checkpoint's R²

    # --- GPU shuffle buffer of (Z_enc, Z_flux) pairs, in Reactant device memory
    tb_d, hb_d = host_buffer(d_enc, GRID^2, B); tb_f, hb_f = host_buffer(D_FLUX, GRID^2, B)
    Xb = rdev(zeros(Float32, d_enc, GRID^2, S)); Yb = rdev(zeros(Float32, D_FLUX, GRID^2, S))
    t0 = time()
    dr = @compile draw_replace!(Xb, Yb, rdev(collect(1:B)), rdev(hb_d), rdev(hb_f))
    @printf("compiled shuffle buffer: %.0f s\n", time() - t0); flush(stdout)
    stream = py.train_stream(B, o["workers"], o["seed"] + step0); nextb = pybuiltins.next
    filled, step, ema, seen, t0 = 0, step0, NaN, 0, time()
    local r
    while step < o["steps"]
        x = nextb(stream)
        n = pyconvert(Int, m.encode_to_host(x, tb_d, tb_f)); PythonCall.pydel!(x)
        n == B || error("short train batch")
        xn, yn = rdev(hb_d), rdev(hb_f)
        if filled < S                                                  # fill phase: put the batch into slots filled+1:filled+B
            dr(Xb, Yb, rdev(collect(filled+1:filled+B)), xn, yn)
            filled += B
            filled == S && (t0 = time(); seen = 0; @printf("shuffle buffer full (%d pairs)\n", S); flush(stdout))
            continue
        end
        xs, ys = dr(Xb, Yb, rdev(randperm(S)[1:B]), xn, yn)
        step += 1; seen += B
        set_eta!(ts.optimizer_state, Reactant.ConcreteRNumber(Float32(lr_at(step))))
        _, loss, _, ts = Training.single_train_step!(AutoEnzyme(), obj, (xs, ys), ts)
        if step == step0 + 1
            l = Float32(loss); @printf("first step (includes XLA compile of the training step): %.0f s\n", time() - t0)
            flush(stdout); t0 = time(); seen = 0
        end
        step % o["gc-every"] == 0 && GC.gc(false)                      # release finalized device buffers
        if step % 50 == 0
            l = Float32(loss); ema = isnan(ema) ? l : 0.9 * ema + 0.1 * l
            mem = gpu_mem(torch)
            log_value(lg, "train/loss", l; step = step); log_value(lg, "train/loss_ema", ema; step = step)
            log_value(lg, "train/lr", lr_at(step); step = step); log_value(lg, "train/img_per_s", seen / (time() - t0); step = step)
            log_value(lg, "mem/device_used_gib", mem.device_used; step = step)
            log_value(lg, "mem/torch_reserved_gib", mem.torch_reserved; step = step)
        end
        if step % o["eval-every"] == 0 || step == o["steps"]
            r = evaluate(step, ema, seen / (time() - t0))
        end
    end
    open(joinpath(ROOT, "output", "results", "r2_$name.txt"), "w") do f
        println(f, "r2_mean $(r.r2_mean)\nr2_pooled $(r.r2_pooled)\ncos $(r.cos)\nr2_cell (14×14, rows = image rows)")
        for i ∈ 1:GRID; println(f, join((@sprintf("%.3f", v) for v ∈ r.r2_cell[i, :]), " ")); end
    end
    close(csv); close(lg)
    stream.close()                                                     # terminate loader workers (no shutdown handshake)
    @printf("done: %d steps in %.1f min → %s\n", step - step0, (time() - t0) / 60, out)
    flush(stdout); flush(stderr)
    # Everything is written and closed. _exit skips Julia's and Python's atexit hooks (multiprocessing joins its
    # children there): the process ends now, whatever state a child is in.
    ccall(:_exit, Cvoid, (Cint,), 0)
end

main(ARGS)

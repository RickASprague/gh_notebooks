#!/usr/bin/env -S JULIA_NUM_THREADS=1 GLIBC_TUNABLES=glibc.rtld.execstack=2 julia --project=@script
#=
R² of a trained predictor on the held-out images val[10000 : 15120], the same set train.jl evaluates on:

    src/evaluate.jl --encoder dino [--weights output/weights/dino.jls] [--n 5120]

Prints it next to the value recorded at the end of training (output/results/r2_<encoder>.txt). The predictor runs in
FP32 here (training evaluates in BF16), so the two may differ in the fourth decimal.
=#
ENV["HF_HOME"] = "/cache/hf"; ENV["HF_HUB_OFFLINE"] = "1"
ENV["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
ENV["XLA_REACTANT_GPU_PREALLOCATE"] = "false"
include(joinpath(@__DIR__, "FluxLatent.jl"))
using .FluxLatent, Lux, Reactant, PythonCall, Printf

const ROOT = dirname(@__DIR__)

function main(args)
    o = Dict(args[i][3:end] => args[i+1] for i ∈ 1:2:length(args))
    enc = get(o, "encoder", "dino"); NE = parse(Int, get(o, "n", "5120")); C = 256
    NE % C == 0 || error("--n must be a multiple of $C")
    py = FluxLatent.Py_[]; torch = pyimport("torch"); torch.zeros(1; device = "cuda")
    ck = load_ckpt(get(o, "weights", joinpath(ROOT, "output", "weights", "$enc.jls")))
    m = load_models(enc)
    m.enc_mu = torch.tensor(ck.enc_mu, device = "cuda"); m.enc_sd = torch.tensor(ck.enc_sd, device = "cuda")

    Reactant.set_default_backend("gpu"); dev = reactant_device()
    model = Predictor(; ck.meta.arch...); ps = dev(ck.ps); st = dev(Lux.testmode(ck.st))
    t_x, X = host_buffer(D_ENC[enc], GRID^2, C); t_y, Y = host_buffer(D_FLUX, GRID^2, C)
    g(x, ps, st) = first(model(x, ps, st))
    ĝ = @compile g(dev(X), ps, st)

    Z = Array{Float32}(undef, D_FLUX, GRID^2, NE); Ẑ = similar(Z)
    for (k, b) ∈ enumerate(py.val_loader(10_000, NE, C))
        pyconvert(Int, m.encode_to_host(b[0], t_x, t_y)) == C || error("short batch")
        s = (k-1)*C+1:k*C
        Z[:, :, s] .= Y; Ẑ[:, :, s] .= Array(ĝ(dev(copy(X)), ps, st))
    end
    r = r2_metrics(Ẑ, Z)
    @printf("%-5s  %d images   R² mean %.4f   pooled %.4f   cos %.4f\n", enc, NE, r.r2_mean, r.r2_pooled, r.cos)
    rec = joinpath(ROOT, "output", "results", "r2_$enc.txt")
    isfile(rec) && println("recorded: ", join(readlines(rec)[1:3], "   "))
    flush(stdout); ccall(:_exit, Cvoid, (Cint,), 0)                    # skip Python's atexit joins, as in train.jl
end

main(ARGS)

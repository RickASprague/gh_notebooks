#!/usr/bin/env -S JULIA_NUM_THREADS=1 GLIBC_TUNABLES=glibc.rtld.execstack=2 julia --project=@script
#=
Decode what each predictor makes of an image, one row per image:

    input x | D(Z_flux) | D(ĝ(DINOv3 tokens)) | D(ĝ(I-JEPA tokens))

D is the frozen FLUX.2 decoder and D(Z_flux) the VAE's own reconstruction, the best any predictor can do.

    src/figure.jl --val 10000,10001 --output output/results/examples.png     # ImageNet val images (0-based)
    src/figure.jl --image a.jpg,b.jpg --output out.png                       # any image files (center 224×224 crop)
=#
ENV["HF_HOME"] = "/cache/hf"; ENV["HF_HUB_OFFLINE"] = "1"
include(joinpath(@__DIR__, "FluxLatent.jl"))
using .FluxLatent, Lux, PythonCall, Printf

const ROOT = dirname(@__DIR__)

function main(args)
    o = Dict(args[i][3:end] => args[i+1] for i ∈ 1:2:length(args))
    haskey(o, "val") ⊻ haskey(o, "image") || error("give --val I,J,… or --image PATH,PATH,…")
    py = FluxLatent.Py_[]; torch = pyimport("torch")
    xs = haskey(o, "val") ? [py.load_val(parse(Int, s)) for s ∈ split(o["val"], ',')] : [py.load_file(s) for s ∈ split(o["image"], ',')]
    x = torch.cat(pylist(xs)); B = length(xs)
    cols, titles = Any[x], ["input", "FLUX.2 VAE alone"]
    Z = nothing
    for (enc, title) ∈ (("dino", "from DINOv3 tokens"), ("ijepa", "from I-JEPA tokens"))
        ck = load_ckpt(joinpath(ROOT, "output", "weights", "$enc.jls"))
        m = load_models(enc)
        m.enc_mu = torch.tensor(ck.enc_mu, device = "cuda"); m.enc_sd = torch.tensor(ck.enc_sd, device = "cuda")
        t_x, X = host_buffer(D_ENC[enc], GRID^2, B); t_y, Y = host_buffer(D_FLUX, GRID^2, B)
        m.encode_to_host(x, t_x, t_y)
        if Z === nothing
            Z = copy(Y); push!(cols, m.decode_host(Z))
        end
        Ẑ, _ = Predictor(; ck.meta.arch...)(copy(X), ck.ps, Lux.testmode(ck.st))     # a few images: plain CPU Lux
        push!(cols, m.decode_host(Ẑ)); push!(titles, title)
        @printf("%-5s  latent MSE %.4f   cos %.4f\n", enc, sum(abs2, Ẑ .- Z) / length(Z), r2_metrics(Ẑ, Z).cos)
    end
    println(py.save_png(py.panel(pylist(cols)), get(o, "output", joinpath(ROOT, "output", "results", "examples.png")), pylist(titles)))
end

main(ARGS)

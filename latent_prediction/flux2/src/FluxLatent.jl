"""
Predict the FLUX.2 VAE latent of an image from the patch tokens a frozen encoder (DINOv3 or I-JEPA) gives for it.

    Ẑ_flux = g_φ(Z_enc),   L = mean (Ẑ_flux − Z_flux)²

The frozen models run in PyTorch inside this process (PythonCall, `python/pyside.py`). Their outputs are copied into
pinned host buffers that Julia wraps once as Arrays; training compiles through Reactant (XLA) with Enzyme AD.
This module is device-neutral: it returns CPU arrays and parameters, and the scripts choose the device.

Layout: features first. Torch's row-major B × 196 × D is Julia's column-major D × 196 × B.
"""
module FluxLatent

# PythonCall uses this project's uv environment (../.venv, `uv sync`), not a CondaPkg-managed Python.
ENV["JULIA_CONDAPKG_BACKEND"] = "Null"
ENV["JULIA_PYTHONCALL_EXE"] = joinpath(dirname(@__DIR__), ".venv", "bin", "python")

using Lux, NNlib, Optimisers, PythonCall, Random, Statistics, LinearAlgebra, Serialization

export Py_, load_models, host_buffer, Predictor, r2_metrics, save_ckpt, load_ckpt, GRID, D_ENC, D_FLUX

include("model.jl")                            # GRID, D_ENC, D_FLUX, Predictor (pure Lux)

# ----------------------------------------------------------------------------- Python side
const Py_ = Ref{Py}()          # the pyside module

function __init__()
    pyimport("sys").path.insert(0, normpath(joinpath(@__DIR__, "..", "python")))
    Py_[] = pyimport("pyside")
end

"Load a frozen encoder (\"dino\" or \"ijepa\") and the FLUX.2 VAE."
load_models(encoder; vae_chunk = 64) = Py_[].Models(encoder; vae_chunk = vae_chunk)

"""
    t, A = host_buffer(dims...)

A zero-filled pinned float32 host tensor `t` (torch, shape reverse(dims)) and a Julia Array `A` of size `dims`
over the same memory. Torch copies GPU results into `t`; Julia reads `A`. Keep `t` alive while `A` is used.
"""
function host_buffer(dims::Int...)
    t = Py_[].host_buffer(reverse(dims)...)
    A = unsafe_wrap(Array, Ptr{Float32}(pyconvert(UInt, t.data_ptr())), dims)
    return t, A
end

# ----------------------------------------------------------------------------- metrics
"""
R² of a prediction Ŷ against Y (both D × T × N, host arrays): per channel (pooled over cells and images), per cell
(pooled over channels), overall pooled; plus the mean cosine similarity between predicted and true tokens.

    R²_c = 1 − Σ_{t,n} (ŷ − y)² / Σ_{t,n} (y − ȳ_c)²
"""
function r2_metrics(Yhat::AbstractArray{<:Real,3}, Y::AbstractArray{<:Real,3})
    E = (Yhat .- Y) .^ 2
    ybar_c = mean(Y; dims = (2, 3))
    sse_c = vec(sum(E; dims = (2, 3)))
    sst_c = vec(sum((Y .- ybar_c) .^ 2; dims = (2, 3)))
    ybar_t = mean(Y; dims = 3)
    sse_t = vec(sum(E; dims = (1, 3)))
    sst_t = vec(sum((Y .- ybar_t) .^ 2; dims = (1, 3)))
    cos = sum(Yhat .* Y; dims = 1) ./ (sqrt.(sum(Yhat .^ 2; dims = 1)) .* sqrt.(sum(Y .^ 2; dims = 1)) .+ 1f-8)
    r2_c = 1 .- sse_c ./ sst_c
    (r2_mean = mean(r2_c), r2_pooled = 1 - sum(sse_c) / sum(sst_c), cos = mean(cos),
     r2_channel = r2_c, r2_cell = permutedims(reshape(1 .- sse_t ./ sst_t, GRID, GRID)))   # rows = image rows
end

# ----------------------------------------------------------------------------- checkpoints
"Optimizer moments only: the tree of `Leaf.state`s as CPU arrays (rules hold device handles; never serialize them)."
opt_moments(x) = nothing
opt_moments(t::Union{NamedTuple,Tuple}) = map(opt_moments, t)
opt_moments(leaf::Optimisers.Leaf) = cpu_device()(leaf.state)

"""
Checkpoint: parameters, states, config, encoder stats, and (for exact resume) the training step and the optimizer
moments, all plain CPU arrays and strings — nothing that points into Python or device memory, which would be a
dangling handle in the next process. Written to a temp file and renamed, so a crash mid-write never leaves a
broken checkpoint.
"""
function save_ckpt(path, ps, st, meta, enc_mu, enc_sd; step = nothing, opt_state = nothing)
    cpu = cpu_device()
    tmp = path * ".partial"
    serialize(tmp, (ps = cpu(ps), st = cpu(st), meta = meta, enc_mu = Array(enc_mu), enc_sd = Array(enc_sd),
                    step = step, opt_state = opt_state === nothing ? nothing : opt_moments(opt_state)))
    mv(tmp, path; force = true)
end
load_ckpt(path) = deserialize(path)

end # module

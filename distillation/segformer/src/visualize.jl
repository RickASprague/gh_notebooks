#!/usr/bin/env -S GLIBC_TUNABLES=glibc.rtld.execstack=2 julia -t 8 --project=@.
# Viewer for Cityscapes val (half res), 4×2: image | gtFine; SegFormer | its errors; DINOv3 probe | its errors;
# I-JEPA probe | its errors (errors vs gtFine, wrong pixels in the predicted class's color),
# with a frame slider, ◀ ▶ buttons and per-frame mIoU (vs gtFine) in each title.
#
#   ./visualize.jl                          # web viewer on http://127.0.0.1:8050 (WGLMakie + Bonito)
#   ./visualize.jl port=8051 frame=42
#   ./visualize.jl png=output/results/frame_042.png frame=42     # one static PNG (CairoMakie), no server
#
# Weights: output/weights/probe_dino*.jld2, output/weights/probe_jepa*.jld2 written by probe.jl (≥ 10 epochs); override
# with dino=<file> jepa=<file>. A missing file just leaves that panel empty.
# Tunnel from the laptop, then open http://localhost:8050 there:
#   ssh -p 22222 -N -L 8050:localhost:8050 sprague_rick@rastardev.mynetgear.com
#
# Probe on the CPU: logits = upsample(W·((f − μ) ⊘ σ) + b), the same bilinear ×4 matrices as probe.jl.

using JLD2, PNGFiles, Colors, Statistics, Printf
const N0f8 = Colors.FixedPointNumbers.N0f8
include(joinpath(@__DIR__, "NpyMmap.jl")); using .NpyMmap

const NC   = 19
const EMB  = "/data/embed/cityscape"
const WEIGHTS = joinpath(dirname(@__DIR__), "output", "weights")
const FEATF = Dict("dino" => "$EMB/dino/dinov3-vitl16-pretrain-lvd1689m/val.patch.npy",
                   "jepa" => "$EMB/jepa/ijepa_vitg16_22k/val.tokens.npy")
const LOGITS = "/data/tmp/cityscape/segformer/val.logits.npy"
# Cityscapes trainId palette (cityscapesScripts labels.py); 255 → black
const PALETTE = RGB{N0f8}[RGB{N0f8}(r / 255, g / 255, b / 255) for (r, g, b) ∈ (
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153), (153, 153, 153),
    (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32))]
const VOID = RGB{N0f8}(0, 0, 0)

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
const A_W, A_H = interp_matrix(256, 64), interp_matrix(128, 32)

struct Probe
    W::Matrix{Float32}; b::Vector{Float32}; μ::Vector{Float32}; σ::Vector{Float32}
    X                                       # val tokens memmap (D, 64, 32, N)
    label::String
end

function load_probe(feat, file)
    file === nothing && return nothing
    d = load(file)
    Probe(d["W"], d["b"], d["μ"], d["σ"], npy_mmap(FEATF[feat]), @sprintf("%s probe (val %.3f)", feat == "dino" ? "DINOv3" : "I-JEPA", d["miou"]))
end

"Newest output/weights/probe_<feat>*.jld2, or nothing."
function find_weights(feat)
    fs = filter(f -> startswith(f, "probe_$feat") && endswith(f, ".jld2") && !occursin("bf16", f), readdir(WEIGHTS))
    isempty(fs) ? nothing : joinpath(WEIGHTS, last(sort(fs; by = f -> mtime(joinpath(WEIGHTS, f)))))
end

"Probe trainId map (256 × 128) for frame i."
function predict(p::Probe, i)
    D = size(p.X, 1)
    f = (Float32.(reshape(view(p.X, :, :, :, i), D, :)) .- p.μ) ./ p.σ      # (D, 64·32)
    z = reshape(p.W * f .+ p.b, NC, 64, 32)
    y = similar(z, 256, 128, NC)
    for c ∈ 1:NC
        y[:, :, c] = A_W * z[c, :, :] * A_H'
    end
    UInt8.(dropdims(map(I -> I[3] - 1, argmax(y; dims = 3)); dims = 3))
end

argmax_logits(L, i) = UInt8.(dropdims(map(I -> I[3] - 1, argmax(view(L, :, :, :, i); dims = 3)); dims = 3))

colorize(lbl) = map(l -> l == 0xff ? VOID : PALETTE[l+1], lbl)

"Mean IoU over classes present in gt or prediction (gt 255 ignored)."
function frame_miou(pred, gt)
    ious = Float64[]
    for c ∈ 0x00:UInt8(NC - 1)
        valid = gt .!= 0xff
        p = (pred .== c) .& valid; g = gt .== c
        u = count(p .| g); u == 0 && continue
        push!(ious, count(p .& g) / u)
    end
    isempty(ious) ? NaN : mean(ious)
end

"RGB 2048×1024 → 512×256 (4×4 box mean), as a (W, H) matrix for Makie."
function rgb_small(path)
    im = PNGFiles.load(path)                               # (H, W) RGB
    H, W = size(im) .÷ 4
    out = Matrix{RGB{N0f8}}(undef, W, H)
    for x ∈ 1:W, y ∈ 1:H
        blk = view(im, 4y-3:4y, 4x-3:4x)
        out[x, y] = RGB{N0f8}(mean(red.(blk)), mean(green.(blk)), mean(blue.(blk)))
    end
    out
end

function main()
    kv = Dict(Pair(split(a, '='; limit = 2)...) for a ∈ ARGS)
    paths = npy_strings("$EMB/val/paths.npy"); N = length(paths)
    G = npy_mmap("$EMB/val/gt_trainid.npy"); L = npy_mmap(LOGITS)
    probes = [load_probe(f, get(kv, f, find_weights(f))) for f ∈ ("dino", "jepa")]
    start = parse(Int, get(kv, "frame", "1"))

    function panels(i)
        gt = G[2:4:end, 2:4:end, i]                        # (256, 128) nearest subsample
        t = argmax_logits(L, i)
        # error map vs gtFine: wrong pixels in the predicted class's color, right = black, ignore = light gray
        errmap(y) = map((g, q) -> g == 0xff ? RGB{N0f8}(0.75, 0.75, 0.75) : q == g ? RGB{N0f8}(0, 0, 0) : PALETTE[q+1], gt, y)
        imgs = Any[rgb_small(paths[i]), colorize(gt)]
        titles = ["$(replace(basename(paths[i]), "_leftImg8bit.png" => ""))  [$i/$N]", "gtFine"]
        rows = [("SegFormer-B5 teacher (val 0.778)", t)]
        for (name, p) ∈ (("DINOv3", probes[1]), ("I-JEPA", probes[2]))      # best → worst
            push!(rows, p === nothing ? ("$name probe (no weights)", nothing) : (p.label, predict(p, i)))
        end
        for (label, y) ∈ rows
            if y === nothing
                append!(imgs, [fill(VOID, 256, 128), fill(VOID, 256, 128)]); append!(titles, [label, ""])
                continue
            end
            m = frame_miou(y, gt)
            agree = y === t ? "" : @sprintf(" · agrees w/ teacher %.1f%%", 100mean(y .== t))
            push!(imgs, colorize(y)); push!(titles, @sprintf("%s\nframe mIoU %.3f%s", label, m, agree))
            push!(imgs, errmap(y)); push!(titles, @sprintf("errors vs gtFine (%.1f%% of labeled px wrong)\nwrong px in predicted class color · right black · ignore gray",
                                                         100mean(y[gt .!= 0xff] .!= gt[gt .!= 0xff])))
        end
        imgs, titles
    end

    if haskey(kv, "png")
        @eval using CairoMakie
        Base.invokelatest(render_png, kv["png"], panels(start)...)
    else
        @eval using WGLMakie, Bonito
        Base.invokelatest(serve, panels, start, N, parse(Int, get(kv, "port", "8050")))
    end
end

function layout!(fig, imgs, titles)
    axes = []
    for (k, pos) ∈ enumerate(((r, c) for r ∈ 1:4 for c ∈ 1:2))
        ax = Main.Axis(fig[pos...]; title = titles[k], aspect = Main.DataAspect(), yreversed = true, titlesize = 12)
        Main.hidedecorations!(ax)
        push!(axes, ax)
    end
    obs = [Main.Observable(im) for im ∈ imgs]
    for (ax, o) ∈ zip(axes, obs)
        Main.image!(ax, o; interpolate = false)
    end
    leg = fig[5, 1:2] = Main.GridLayout()
    names = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation",
             "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
    Main.Legend(leg[1, 1], [Main.PolyElement(color = c) for c ∈ PALETTE], names; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 11, patchsize = (12, 12))
    axes, obs
end

function render_png(file, imgs, titles)
    fig = Main.Figure(size = (1150, 1500))
    layout!(fig, imgs, titles)
    Main.save(file, fig); println("wrote $file")
end

function serve(panels, start, N, port)
    app = Main.App() do session
        fig = Main.Figure(size = (1150, 1560))
        imgs, titles = panels(start)
        axes, obs = layout!(fig, imgs, titles)
        ctl = fig[6, 1:2] = Main.GridLayout()
        prev = Main.WGLMakie.Makie.Button(ctl[1, 1]; label = "◀")
        sl = Main.WGLMakie.Makie.Slider(ctl[1, 2]; range = 1:N, startvalue = start)
        nxt = Main.WGLMakie.Makie.Button(ctl[1, 3]; label = "▶")
        Main.on(prev.clicks) do _; Main.set_close_to!(sl, max(sl.value[] - 1, 1)); end
        Main.on(nxt.clicks) do _; Main.set_close_to!(sl, min(sl.value[] + 1, N)); end
        Main.on(sl.value) do i
            imgs, titles = panels(i)
            for (o, im) ∈ zip(obs, imgs); o[] = im; end
            for (ax, t) ∈ zip(axes, titles); ax.title = t; end
        end
        fig
    end
    server = Main.Bonito.Server(app, "127.0.0.1", port)
    println("serving on http://127.0.0.1:$port  (tunnel: ssh -p 22222 -N -L $port:localhost:$port sprague_rick@rastardev.mynetgear.com)")
    wait(server)
end

main()

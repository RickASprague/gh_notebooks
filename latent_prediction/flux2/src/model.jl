# The predictor g_φ: Z_enc (D × 196 × B) → Ẑ_flux (128 × 196 × B). Pure Lux, no Python; included by FluxLatent.jl.
#
# Requires in the including scope: `using Lux, NNlib, Random`.

const GRID = 14
const T_TOK = GRID * GRID
const D_ENC = Dict("dino" => 1024, "ijepa" => 1408)      # token width: DINOv3 ViT-L/16, I-JEPA ViT-g/16
const D_FLUX = 128

"Multi-head self-attention over the token axis of a D × T × B array."
struct MHA <: Lux.AbstractLuxContainerLayer{(:qkv, :proj)}
    qkv::Dense
    proj::Dense
    nheads::Int
end
MHA(d::Int, h::Int) = MHA(Dense(d => 3d), Dense(d => d), h)

function (m::MHA)(x, ps, st)
    qkv, st_qkv = m.qkv(x, ps.qkv, st.qkv)
    d = size(x, 1)
    q, k, v = qkv[1:d, :, :], qkv[d+1:2d, :, :], qkv[2d+1:3d, :, :]
    y, _ = NNlib.dot_product_attention(q, k, v; nheads = m.nheads)
    o, st_proj = m.proj(y, ps.proj, st.proj)
    return o, (qkv = st_qkv, proj = st_proj)
end

"Learned 2-D position embedding, one d-vector per grid cell (row-major cells, same order as the tokens)."
struct AddPos <: Lux.AbstractLuxLayer
    d::Int
    T::Int
end
Lux.initialparameters(rng::AbstractRNG, l::AddPos) = (pos = 0.02f0 .* randn(rng, Float32, l.d, l.T),)
(l::AddPos)(x, ps, st) = (x .+ ps.pos, st)

LN(d) = LayerNorm((d, 1); dims = 1)            # normalize each token over its d channels

block(d, h) = Chain(
    SkipConnection(Chain(LN(d), MHA(d, h)), +),
    SkipConnection(Chain(LN(d), Dense(d => 4d, gelu), Dense(4d => d)), +),
)

"""
    Predictor(; d_in, d_out, width, depth, heads)

depth > 0: Dense(d_in → width) + position → `depth` pre-norm transformer blocks → LayerNorm → Dense(width → d_out).
depth = 0: a single per-token Dense(d_in → d_out): the linear baseline (no context, no position).
"""
function Predictor(; d_in, d_out = D_FLUX, width = 384, depth = 6, heads = 6)
    depth == 0 && return Chain(Dense(d_in => d_out))
    Chain(Dense(d_in => width), AddPos(width, T_TOK), (block(width, heads) for _ ∈ 1:depth)...,
          LN(width), Dense(width => d_out))
end

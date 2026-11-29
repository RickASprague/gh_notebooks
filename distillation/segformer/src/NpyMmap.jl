"""
    NpyMmap

Zero-copy, read-only memory mapping of NumPy `.npy` files.

`npy_mmap(path)` parses the header (format v1: 2-byte header length; v2/v3: 4-byte),
supports `<f2`, `<f4`, `<f8`, `<i4`, `<i8`, `|i1`, `|u1` and fixed-width bytes `|S<k>`, C order only, and returns
`Mmap.mmap(io, Array{T,N}, reverse(shape), header_end)`.

- `|S<k>` arrays map as a `k × shape...` `UInt8` array (one zero-padded string per column);
  `npy_strings(path)` decodes a 1-d one to `Vector{String}`.
- 0-d arrays (shape `()`) return the scalar value itself, e.g. `npy_mmap("00/N.npy") == 4541`.

Because NumPy is C (row-major) and Julia is column-major, the dims come out REVERSED:
a NumPy array of shape (N, rows, cols, D) appears in Julia as size (D, cols, rows, N), and
numpy `a[i, r, c, :]` == julia `A[:, c+1, r+1, i+1]`. No data is copied or transposed.
"""
module NpyMmap

using Mmap

export npy_mmap, npy_header, npy_strings

const MAGIC = UInt8[0x93, UInt8('N'), UInt8('U'), UInt8('M'), UInt8('P'), UInt8('Y')]
const DTYPES = Dict("<f2" => Float16, "<f4" => Float32, "<f8" => Float64, "<i4" => Int32, "<i8" => Int64, "|i1" => Int8, "|u1" => UInt8)

"""Parse the .npy header; returns (T, shape::Tuple (numpy order), header_end::Int).
For `|S<k>` the element type is UInt8 and k is appended to the shape (numpy order)."""
function npy_header(io::IO)
    seekstart(io)
    read(io, 6) == MAGIC || error("not a .npy file")
    major = read(io, UInt8); _minor = read(io, UInt8)
    hlen = major == 1 ? Int(ltoh(read(io, UInt16))) :
           major in (2, 3) ? Int(ltoh(read(io, UInt32))) : error("unsupported .npy version $major")
    header = String(read(io, hlen))
    header_end = position(io)
    m = match(r"'descr'\s*:\s*'([^']*)'", header); m === nothing && error("no descr: $header")
    descr = m.captures[1]
    sm = match(r"^\|S(\d+)$", descr)
    sm === nothing && !haskey(DTYPES, descr) && error("unsupported dtype $descr (<f2 <f4 <f8 <i4 <i8 |i1 |u1 |S<k>)")
    m = match(r"'fortran_order'\s*:\s*(True|False)", header)
    (m === nothing || m.captures[1] == "True") && error("only C-order arrays are supported")
    m = match(r"'shape'\s*:\s*\(([^)]*)\)", header); m === nothing && error("no shape: $header")
    shape = Tuple(parse(Int, s) for s in split(m.captures[1], ',') if !isempty(strip(s)))
    sm === nothing && return DTYPES[descr], shape, header_end
    return UInt8, (shape..., parse(Int, sm.captures[1])), header_end
end

"""Memory-map `path` read-only. Returns an `Array{T,N}` of size `reverse(numpy shape)`."""
function npy_mmap(path::AbstractString)
    io = open(path, "r")
    T, shape, header_end = npy_header(io)
    if isempty(shape)                       # 0-d: return the scalar
        seek(io, header_end); v = ltoh(read(io, T)); close(io); return v
    end
    return Mmap.mmap(io, Array{T,length(shape)}, reverse(shape), header_end)
end

"""Decode a 1-d `|S<k>` .npy (e.g. paths.npy) into `Vector{String}` (trailing NULs stripped)."""
function npy_strings(path::AbstractString)
    B = npy_mmap(path)
    ndims(B) == 2 && eltype(B) == UInt8 || error("$path is not a 1-d |S<k> array")
    return [String(rstrip(String(B[:, j]), '\0')) for j in axes(B, 2)]
end

end # module

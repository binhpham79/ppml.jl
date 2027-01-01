# High-precision numerical utilities mirroring Mata primitives

const LIBM = Base.Math.libm

@inline c_lgamma(x::Float64) = ccall((:lgamma, LIBM), Float64, (Float64,), x)
@inline c_erfc(x::Float64)   = ccall((:erfc,   LIBM), Float64, (Float64,), x)

# Neumaier compensated summation (equivalent to Mata's quadsum / quadcross)
@inline function quadsum(x::AbstractVector{Float64})::Float64
    s = 0.0
    c = 0.0
    @inbounds for i in eachindex(x)
        xi = x[i]
        t = s + xi
        c += abs(s) >= abs(xi) ? (s - t) + xi : (xi - t) + s
        s = t
    end
    return s + c
end

@inline function quadsum_weighted(x::AbstractVector{Float64}, w::AbstractVector{Float64})::Float64
    s = 0.0
    c = 0.0
    @inbounds for i in eachindex(x)
        v = x[i] * w[i]
        t = s + v
        c += abs(s) >= abs(v) ? (s - t) + v : (v - t) + s
        s = t
    end
    return s + c
end

@inline function quaddot(a::AbstractVector{Float64}, b::AbstractVector{Float64})::Float64
    s = 0.0
    c = 0.0
    @inbounds for i in eachindex(a)
        v = a[i] * b[i]
        t = s + v
        c += abs(s) >= abs(v) ? (s - t) + v : (v - t) + s
        s = t
    end
    return s + c
end

@inline function quaddot_weighted(a::AbstractVector{Float64}, b::AbstractVector{Float64},
                                  w::AbstractVector{Float64})::Float64
    s = 0.0
    c = 0.0
    @inbounds for i in eachindex(a)
        v = w[i] * a[i] * b[i]
        t = s + v
        c += abs(s) >= abs(v) ? (s - t) + v : (v - t) + s
        s = t
    end
    return s + c
end

function quadcross(X::AbstractMatrix{Float64}, w::Union{Nothing, AbstractVector{Float64}},
                   Y::AbstractMatrix{Float64})::Matrix{Float64}
    k1 = size(X, 2)
    k2 = size(Y, 2)
    n  = size(X, 1)
    M  = Matrix{Float64}(undef, k1, k2)
    if w === nothing
        @inbounds for j in 1:k2, i in 1:k1
            M[i, j] = quaddot(view(X, :, i), view(Y, :, j))
        end
    else
        @inbounds for j in 1:k2, i in 1:k1
            M[i, j] = quaddot_weighted(view(X, :, i), view(Y, :, j), w)
        end
    end
    return M
end

function quadcross(X::AbstractMatrix{Float64}, Y::AbstractMatrix{Float64})::Matrix{Float64}
    return quadcross(X, nothing, Y)
end

# Symmetric upper-triangle compensated Gram matrix X' * diag(w) * X (2x faster than full quadcross)
function quadcross_sym(X::AbstractMatrix{Float64},
                       w::Union{Nothing, AbstractVector{Float64}} = nothing)::Matrix{Float64}
    k = size(X, 2)
    M = Matrix{Float64}(undef, k, k)
    if w === nothing
        @inbounds for j in 1:k
            xj = view(X, :, j)
            for i in 1:j
                v = quaddot(view(X, :, i), xj)
                M[i, j] = v
                M[j, i] = v
            end
        end
    else
        @inbounds for j in 1:k
            xj = view(X, :, j)
            for i in 1:j
                v = quaddot_weighted(view(X, :, i), xj, w)
                M[i, j] = v
                M[j, i] = v
            end
        end
    end
    return M
end

function quadcross_vec(X::AbstractMatrix{Float64}, w::Union{Nothing, AbstractVector{Float64}},
                       y::AbstractVector{Float64})::Vector{Float64}
    k = size(X, 2)
    v = Vector{Float64}(undef, k)
    if w === nothing
        @inbounds for i in 1:k
            v[i] = quaddot(view(X, :, i), y)
        end
    else
        @inbounds for i in 1:k
            v[i] = quaddot_weighted(view(X, :, i), y, w)
        end
    end
    return v
end

# Mata's edittozerotol(x, tol)
@inline function edittozerotol!(X::AbstractArray{Float64}, tol::Float64)
    @inbounds for i in eachindex(X)
        if abs(X[i]) <= tol
            X[i] = 0.0
        end
    end
    return X
end

@inline edittozerotol(x::Float64, tol::Float64) = abs(x) <= tol ? 0.0 : x
@inline edittozerotol(X::AbstractArray{Float64}, tol::Float64) = edittozerotol!(copy(X), tol)

@inline function safe_divide(num::Float64, den::Float64, epsi::Float64 = eps(Float64))::Float64
    return num / max(den, epsi)
end

# Mata's invsym(A, order): symmetric Gauss-Jordan sweep with Stata's collinearity tolerance.
# For any collinear column (pivot <= tol * orig_diag), sets that row and column to 0.
function invsym_sweep(A::AbstractMatrix{Float64}; order::Union{Nothing, AbstractVector{Int}} = nothing)::Tuple{Matrix{Float64}, BitVector}
    k = size(A, 1)
    @assert size(A, 2) == k
    if k == 0
        return zeros(Float64, 0, 0), BitVector()
    end
    M = 0.5 .* (Matrix{Float64}(A) .+ Matrix{Float64}(A)')
    orig_diag = [M[i, i] for i in 1:k]
    max_diag = maximum(abs.(orig_diag))
    if max_diag == 0.0
        return zeros(Float64, k, k), falses(k)
    end
    # Mata invsym tolerance: 1e-12 relative to original diagonal (and scaled by k)
    tol_base = 1e-12

    piv_order = order === nothing ? collect(1:k) : collect(order)
    kept = trues(k)

    for p in piv_order
        d = M[p, p]
        od = orig_diag[p]
        tol = od > 0 ? tol_base * max(od, eps(Float64)) * k : 0.0
        if od <= 0 || d <= tol || !isfinite(d)
            kept[p] = false
            @inbounds for j in 1:k
                M[p, j] = 0.0
                M[j, p] = 0.0
            end
            continue
        end
        inv_d = 1.0 / d
        @inbounds for j in 1:k
            if j != p
                M[p, j] *= inv_d
            end
        end
        @inbounds for i in 1:k
            if i != p
                mip = M[i, p]
                if mip != 0.0
                    for j in 1:k
                        if j != p
                            M[i, j] -= mip * M[p, j]
                        end
                    end
                end
            end
        end
        @inbounds for i in 1:k
            if i != p
                M[i, p] = -M[i, p] * inv_d
            end
        end
        M[p, p] = inv_d
    end
    # Symmetrize
    @inbounds for j in 1:k, i in j+1:k
        v = 0.5 * (M[i, j] + M[j, i])
        M[i, j] = v
        M[j, i] = v
    end
    return M, kept
end

# Exact mirror of reghdfe_rmcoll(varnames, xx, kept)
function reghdfe_rmcoll(xx::AbstractMatrix{Float64})::Tuple{Matrix{Float64}, Vector{Int}}
    k = size(xx, 1)
    if k == 0
        return zeros(Float64, 0, 0), Int[]
    end
    inv_xx, kept_mask = invsym_sweep(xx; order = 1:k)
    n_drop = k - count(kept_mask)
    if n_drop > 0
        # Double-check with largest-pivot-first ordering (matches Mata's alt_inv_xx fallback)
        d = [xx[i, i] for i in 1:k]
        alt_order = sortperm(d; rev = true)
        alt_inv, alt_kept = invsym_sweep(xx; order = alt_order)
        if k - count(alt_kept) < n_drop
            inv_xx = alt_inv
            kept_mask = alt_kept
        end
    end
    return inv_xx, findall(kept_mask)
end

# Exact mirror of select_not_collinear(x, w, ok_vars)
function select_not_collinear(X::AbstractMatrix{Float64},
                              w::Union{Nothing, AbstractVector{Float64}})::Vector{Int}
    k = size(X, 2)
    k == 0 && return Int[]
    xx = quadcross(X, w, X)
    _, ok_vars = reghdfe_rmcoll(xx)
    return ok_vars
end

# Exact mirror of reghdfe_standardize(A) — divides each col by max(sd, 1e-3)
function standardize_matrix!(A::AbstractMatrix{Float64})::Vector{Float64}
    n, k = size(A)
    stdevs = ones(Float64, k)
    n <= 1 && return stdevs
    @inbounds for j in 1:k
        col = view(A, :, j)
        s1 = quadsum(col)
        s2 = quaddot(col, col)
        v = max(0.0, (s2 - (s1 * s1) / n) / (n - 1))
        sd = max(sqrt(v), 1e-3)
        stdevs[j] = sd
        inv_sd = 1.0 / sd
        for i in 1:n
            col[i] *= inv_sd
        end
    end
    return stdevs
end

function standardize_vector!(v::AbstractVector{Float64})::Float64
    n = length(v)
    n <= 1 && return 1.0
    s1 = quadsum(v)
    s2 = quaddot(v, v)
    var = max(0.0, (s2 - (s1 * s1) / n) / (n - 1))
    sd = max(sqrt(var), 1e-3)
    inv_sd = 1.0 / sd
    @inbounds @simd for i in 1:n
        v[i] *= inv_sd
    end
    return sd
end

# Weighted mean (scalar and matrix columns)
function wmean(x::AbstractVector{Float64}, w::Union{Nothing, AbstractVector{Float64}})::Float64
    w === nothing && return quadsum(x) / length(x)
    sw = quadsum(w)
    return sw == 0.0 ? 0.0 : quadsum_weighted(x, w) / sw
end

function wmean(X::AbstractMatrix{Float64}, w::Union{Nothing, AbstractVector{Float64}})::Vector{Float64}
    return [wmean(view(X, :, j), w) for j in 1:size(X, 2)]
end

# Pivoted QR least squares solve matching Mata's qrsolve(A, b)
function qrsolve_pivoted(A::AbstractMatrix{Float64}, b::AbstractVecOrMat{Float64})
    size(A, 2) == 0 && return b isa AbstractVector ? Float64[] : zeros(Float64, 0, size(b, 2))
    F = qr(A, ColumnNorm())
    # Use Julia's standard tolerance consistent with LAPACK/Mata
    r_diag = abs.(diag(F.R))
    max_r = isempty(r_diag) ? 0.0 : maximum(r_diag)
    tol = max(size(A)...) * eps(Float64) * max_r
    rnk = count(>(tol), r_diag)
    if rnk == 0
        return b isa AbstractVector ? zeros(Float64, size(A, 2)) : zeros(Float64, size(A, 2), size(b, 2))
    end
    if rnk == size(A, 2)
        return F \ b
    end
    # Rank-deficient case: solve on first rnk columns
    Qty = F.Q' * b
    if b isa AbstractVector
        z = zeros(Float64, size(A, 2))
        z[1:rnk] = UpperTriangular(F.R[1:rnk, 1:rnk]) \ Qty[1:rnk]
        x = similar(z)
        x[F.p] = z
        return x
    else
        Z = zeros(Float64, size(A, 2), size(b, 2))
        Z[1:rnk, :] = UpperTriangular(F.R[1:rnk, 1:rnk]) \ Qty[1:rnk, :]
        X = similar(Z)
        X[F.p, :] = Z
        return X
    end
end

# Encode a single vector of IDs to Int32 codes 1..G (first-seen order)
function encode_ids(v::AbstractVector)::Tuple{Vector{Int32}, Int}
    n = length(v)
    codes = Vector{Int32}(undef, n)
    d = Dict{eltype(v), Int32}()
    sizehint!(d, min(n, 1024))
    @inbounds for i in 1:n
        x = v[i]
        codes[i] = get!(d, x) do
            Int32(length(d) + 1)
        end
    end
    return codes, length(d)
end

# Encode interaction of multiple ID vectors into Int32 codes 1..G without string formatting
function encode_interaction(vs::Vector{<:AbstractVector})::Tuple{Vector{Int32}, Int}
    length(vs) == 1 && return encode_ids(vs[1])
    n = length(vs[1])
    encoded = [encode_ids(v) for v in vs]
    # Try Int64 packing if product of cardinalities fits
    prod_ok = true
    strides = Vector{Int64}(undef, length(encoded))
    acc = Int64(1)
    for k in eachindex(encoded)
        strides[k] = acc
        g = Int64(encoded[k][2])
        if g > 0 && acc > div(typemax(Int64) - 1, g)
            prod_ok = false
            break
        end
        acc *= max(g, 1)
    end
    if prod_ok
        keys = Vector{Int64}(undef, n)
        @inbounds for i in 1:n
            key = Int64(0)
            for k in eachindex(encoded)
                key += Int64(encoded[k][1][i] - 1) * strides[k]
            end
            keys[i] = key
        end
        return encode_ids(keys)
    else
        # Fallback: tuple dictionary
        codes = Vector{Int32}(undef, n)
        tup_type = NTuple{length(encoded), Int32}
        d = Dict{tup_type, Int32}()
        @inbounds for i in 1:n
            key = ntuple(k -> encoded[k][1][i], length(encoded))
            codes[i] = get!(d, key) do
                Int32(length(d) + 1)
            end
        end
        return codes, length(d)
    end
end

# Build CSR ordering for levels in 1..G
function build_csr(levels::Vector{Int32}, G::Int)
    n = length(levels)
    counts = zeros(Int, G)
    @inbounds for i in 1:n
        counts[levels[i]] += 1
    end
    info = Vector{Int}(undef, G + 1)
    info[1] = 1
    @inbounds for g in 1:G
        info[g + 1] = info[g] + counts[g]
    end
    pos = copy(info)
    order = Vector{Int}(undef, n)
    inv_order = Vector{Int}(undef, n)
    @inbounds for i in 1:n
        g = levels[i]
        p = pos[g]
        order[p] = i
        inv_order[i] = p
        pos[g] = p + 1
    end
    return counts, order, inv_order, info
end

# Exact upper tail of chi-squared distribution for integer df
function chi2_tail(x::Float64, df::Int)::Float64
    (df <= 0 || x < 0.0 || !isfinite(x)) && return NaN
    x == 0.0 && return 1.0
    h = x / 2.0
    if iseven(df)
        term = total = exp(-h)
        for j in 1:(df ÷ 2 - 1)
            term *= h / j
            total += term
        end
        return clamp(total, 0.0, 1.0)
    else
        total = c_erfc(sqrt(h))
        term = exp(-h) * sqrt(h) / (sqrt(pi) / 2.0)
        for j in 1:((df - 1) ÷ 2)
            total += term
            term *= h / (j + 0.5)
        end
        return clamp(total, 0.0, 1.0)
    end
end

# Two-sided normal p-value
@inline normal_pvalue(z::Float64)::Float64 = isfinite(z) ? c_erfc(abs(z) / sqrt(2.0)) : NaN

# Continued-fraction evaluator for regularized incomplete beta I_x(a, b) (Numerical Recipes betacf)
function _betacf(a::Float64, b::Float64, x::Float64)::Float64
    maxit = 200
    eps_tol = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    abs(d) < fpmin && (d = fpmin)
    d = 1.0 / d
    h = d
    for m in 1:maxit
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        abs(d) < fpmin && (d = fpmin)
        c = 1.0 + aa / c
        abs(c) < fpmin && (c = fpmin)
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        abs(d) < fpmin && (d = fpmin)
        c = 1.0 + aa / c
        abs(c) < fpmin && (c = fpmin)
        d = 1.0 / d
        del = d * c
        h *= del
        abs(del - 1.0) <= eps_tol && break
    end
    return h
end

# Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1, a > 0, b > 0 (pure stdlib)
function betainc_reg(x::Float64, a::Float64, b::Float64)::Float64
    (a <= 0.0 || b <= 0.0 || !isfinite(x) || x < 0.0 || x > 1.0) && return NaN
    x == 0.0 && return 0.0
    x == 1.0 && return 1.0
    log_bt = c_lgamma(a + b) - c_lgamma(a) - c_lgamma(b) + a * log(x) + b * log1p(-x)
    bt = log_bt < -745.0 ? 0.0 : exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0)
        return clamp(bt * _betacf(a, b, x) / a, 0.0, 1.0)
    else
        return clamp(1.0 - bt * _betacf(b, a, 1.0 - x) / b, 0.0, 1.0)
    end
end

# Two-sided Student-t p-value for real df > 0
function t_pvalue(t::Float64, df::Float64)::Float64
    (!isfinite(t) || isnan(df) || df <= 0.0) && return NaN
    isinf(df) && return normal_pvalue(t)
    t == 0.0 && return 1.0
    x = df / (df + t * t)
    return betainc_reg(x, 0.5 * df, 0.5)
end

# Upper tail of F(df1, df2) distribution: P(F > f)
function f_tail(f::Float64, df1::Real, df2::Real)::Float64
    d1 = Float64(df1); d2 = Float64(df2)
    (!isfinite(f) || f < 0.0 || d1 <= 0.0 || d2 <= 0.0 || !isfinite(d1) || !isfinite(d2)) && return NaN
    f == 0.0 && return 1.0
    x = d2 / (d2 + d1 * f)
    return betainc_reg(x, 0.5 * d2, 0.5 * d1)
end

# Upper Student-t quantile: q >= 0 such that P(T_df > q) = p (0 < p < 0.5)
function inv_t_upper(p::Float64, df::Float64)::Float64
    (isnan(p) || p <= 0.0 || p >= 1.0 || isnan(df) || df <= 0.0) && return NaN
    isinf(df) && return _inv_normal_upper(p)
    p == 0.5 && return 0.0
    if p > 0.5
        return -inv_t_upper(1.0 - p, df)
    end
    # Exact closed forms for df == 1 (Cauchy) and df == 2
    if df == 1.0
        return tan(pi * (0.5 - p))
    elseif df == 2.0
        return (1.0 - 2.0 * p) / sqrt(2.0 * p * (1.0 - p))
    end
    # Bracket + safeguarded Newton iteration on f(q) = 0.5 * t_pvalue(q, df) - p
    z = _inv_normal_upper(p)
    # Cornish-Fisher initial guess (excellent for df >= 3)
    q = z + (z^3 + z) / (4.0 * df) + (5.0 * z^5 + 16.0 * z^3 + 3.0 * z) / (96.0 * df^2)
    (!isfinite(q) || q <= 0.0) && (q = z)
    lo = 0.0
    hi = max(2.0 * q, z + 1.0)
    while 0.5 * t_pvalue(hi, df) > p
        lo = hi
        hi *= 2.0
    end
    log_c = c_lgamma(0.5 * (df + 1.0)) - c_lgamma(0.5 * df) - 0.5 * log(df * pi)
    for _ in 1:60
        fval = 0.5 * t_pvalue(q, df) - p
        if abs(fval) <= 1e-13 * max(p, 1e-10)
            break
        end
        if fval > 0.0
            lo = q
        else
            hi = q
        end
        pdf = exp(log_c - 0.5 * (df + 1.0) * log1p((q * q) / df))
        q_new = pdf > 0.0 ? (q + fval / pdf) : 0.5 * (lo + hi)
        if !isfinite(q_new) || q_new <= lo || q_new >= hi
            q_new = 0.5 * (lo + hi)
        end
        if abs(q_new - q) <= 1e-12 * max(1.0, abs(q_new))
            q = q_new
            break
        end
        q = q_new
    end
    return q
end

# Stata-style %9.0g formatting (no leading zero)
function fmt_g(x::Float64)::String
    !isfinite(x) && return isnan(x) ? "." : (x > 0 ? "+Inf" : "-Inf")
    x == 0.0 && return "0"
    s = (1e-4 <= abs(x) < 1.0) ? rstrip(@sprintf("%.7f", x), '0') : @sprintf("%.7g", x)
    return replace(s, r"^(-?)0\." => s"\1.")
end

fmt_commas(n::Integer) = replace(string(n), r"(?<=\d)(?=(\d{3})+$)" => ",")
fmt_commas(n::Float64) = isinteger(n) ? fmt_commas(Int(round(n))) : @sprintf("%.1f", n)

# Exact mirror of Stata's predict_eps(eps_history, eps)
function predict_eps!(eps_history::Vector{Float64}, eps_val::Float64)::Float64
    sz = length(eps_history)
    pos = count(!isnan, eps_history)
    abort_pred = (pos + 1 < sz)
    log_e = log(max(eps_val, eps(Float64)))
    if pos < sz
        eps_history[pos + 1] = log_e
    else
        @inbounds for i in 1:sz-1
            eps_history[i] = eps_history[i + 1]
        end
        eps_history[sz] = log_e
    end
    abort_pred && return NaN
    # Cubic polynomial through 1..sz without intercept (matches Mata lines 36-40)
    rhs = [Float64(i)^p for i in 1:sz, p in 1:3]
    next_rhs = [Float64(sz + 1)^p for p in 1:3]
    coef = qrsolve_pivoted(rhs, eps_history)
    forecast = dot(next_rhs, coef)
    return isfinite(forecast) ? exp(clamp(forecast, -700.0, 700.0)) : NaN
end

# Linear combinations (lincom) and joint Wald tests (wald_test) using full VCV

"""
    LincomResult

Result of a linear combination hypothesis test `H₀: L'β = rhs` (default `rhs = 0`).
Can be printed directly or passed inside `esttab(...; addrows = [...])`.
"""
struct LincomResult
    expr::String
    estimate::Float64
    se::Float64
    z::Float64
    p::Float64
    ci_lo::Float64
    ci_hi::Float64
    level::Float64
    eform::Bool
    rhs::Float64
    df::Float64
end

LincomResult(expr::String, estimate::Float64, se::Float64, z::Float64, p::Float64,
             ci_lo::Float64, ci_hi::Float64, level::Float64, eform::Bool, rhs::Float64) =
    LincomResult(expr, estimate, se, z, p, ci_lo, ci_hi, level, eform, rhs, Inf)

"""
    WaldResult

Result of a joint Wald test `H₀: Rβ = q`.
For `PPMLResult` / `BiasResult`, reports `chi2(df)` and `Prob > chi2`.
For `RegHDFEResult`, reports `F(df, df_r)` and `Prob > F` (matching Stata `test` after `reghdfe`).
Can be printed directly or passed inside `esttab(...; addrows = [...])`.
"""
struct WaldResult
    label::String
    chi2::Float64
    df::Int
    p::Float64
    fstat::Float64
    df_resid::Float64
end

WaldResult(label::String, chi2::Float64, df::Int, p::Float64) =
    WaldResult(label, chi2, df, p, NaN, Inf)

function Base.show(io::IO, r::LincomResult)
    st = _stars_from_p(r.p)
    lbl = r.eform ? "exp(est)" : "est"
    stat_lbl = isfinite(r.df) ? "t" : "z"
    @printf(io, "lincom(%s): %s = %.6f%s (SE = %.6f, %s = %.2f, p = %.5f, %d%% CI = [%.6f, %.6f])",
            r.expr, lbl, r.estimate, st, r.se, stat_lbl, r.z, r.p, Int(round(r.level)), r.ci_lo, r.ci_hi)
end

function Base.show(io::IO, r::WaldResult)
    if isfinite(r.df_resid) && isfinite(r.fstat)
        dfr_s = isinteger(r.df_resid) ? string(Int(round(r.df_resid))) : @sprintf("%.1f", r.df_resid)
        @printf(io, "F(%d, %s) = %.4f  (Prob > F = %.5f)  [%s]", r.df, dfr_s, r.fstat, r.p, r.label)
    else
        @printf(io, "Wald chi2(%d) = %.4f  (Prob > chi2 = %.5f)  [%s]", r.df, r.chi2, r.p, r.label)
    end
end

# Extract coefficient vector, VCV, variable names, and inference df uniformly
function _extract_bV(res::PPMLResult)
    return res.varnames, res.coef, res.vcov, Inf
end

function _extract_bV(res::BiasResult)
    res.adj_beta === nothing && error("BiasResult has no `beta`/`adj_beta` attached; pass `beta=` to ppml_fe_bias")
    res.vcov === nothing && error("BiasResult has no adjusted `vcov` (was `nosterr=true`?)")
    return res.xvars, res.adj_beta, res.vcov, Inf
end

function _extract_bV(res::RegHDFEResult)
    return res.varnames, res.coef, res.vcov, res.df_resid
end

function _extract_bV(res)
    # Supports ETWFEResult (defined after lincom.jl in module load order)
    hasproperty(res, :ppml) && return _extract_bV(res.ppml)
    error("unsupported model type for _extract_bV: $(typeof(res))")
end

# Parse a linear combination string like "d_2224 + dchn_2224", "x1 - 2*x2 + 0.5*x3", or "2 * d_1821 - d_2224"
function _parse_lincom_expr(expr::AbstractString)::Vector{Tuple{String, Float64}}
    s = replace(strip(expr), r"\s+" => "")
    isempty(s) && error("empty lincom expression")
    # Split into signed terms while preserving scientific notation (e.g. 1e-3*x1)
    terms = Tuple{String, Float64}[]
    buf = IOBuffer()
    sign_char = '+'
    chars = collect(s)
    i = 1
    while i <= length(chars)
        ch = chars[i]
        is_split_sign = (ch == '+' || ch == '-') && i > 1 &&
                        !(lowercase(chars[i - 1]) == 'e' && i > 2 && isdigit(chars[i - 2]))
        if is_split_sign
            tok = String(take!(buf))
            !isempty(tok) && push!(terms, _parse_single_lincom_term(sign_char, tok))
            sign_char = ch
        elseif i == 1 && (ch == '+' || ch == '-')
            sign_char = ch
        else
            write(buf, ch)
        end
        i += 1
    end
    tok = String(take!(buf))
    !isempty(tok) && push!(terms, _parse_single_lincom_term(sign_char, tok))
    isempty(terms) && error("could not parse lincom expression: '$expr'")
    return terms
end

function _parse_single_lincom_term(sign_char::Char, tok::AbstractString)::Tuple{String, Float64}
    sgn = sign_char == '-' ? -1.0 : 1.0
    if occursin('*', tok)
        parts = split(tok, '*'; limit = 2)
        p1, p2 = parts[1], parts[2]
        c1 = tryparse(Float64, p1)
        c2 = tryparse(Float64, p2)
        if c1 !== nothing && c2 === nothing
            return (String(p2), sgn * c1)
        elseif c2 !== nothing && c1 === nothing
            return (String(p1), sgn * c2)
        else
            error("invalid lincom term '$tok' (expected coef*var or var*coef)")
        end
    elseif occursin('/', tok)
        parts = split(tok, '/'; limit = 2)
        c2 = tryparse(Float64, parts[2])
        c2 === nothing && error("invalid lincom denominator in '$tok'")
        return (String(parts[1]), sgn / c2)
    else
        return (String(tok), sgn)
    end
end

"""
    lincom(res, expr; rhs=0.0, level=95.0, eform=false, label=nothing)
    lincom(res, terms::AbstractVector; rhs=0.0, level=95.0, eform=false, label=nothing)

Exact linear combination inference using the full variance-covariance matrix (matching Stata's `lincom`).
Works on `PPMLResult`, `BiasResult`, and `RegHDFEResult`.
Uses normal `z` intervals/p-values for `PPMLResult`/`BiasResult` and Student-`t(df_resid)`
for `RegHDFEResult` (matching Stata `lincom` after `reghdfe`).

Examples:
```julia
lincom(res, "d_2224 + dchn_2224")
lincom(res, "d_2224 + dchn_2224"; label = "2022-24 total effect")
lincom(res, "x1 - 2*x2"; eform = true)
lincom(res, [(:d_2224, 1.0), (:dchn_2224, 1.0)])
```
"""
function lincom(res,
                terms_in::AbstractVector{<:Pair};
                rhs::Float64 = 0.0,
                level::Float64 = 95.0,
                eform::Bool = false,
                label::Union{Nothing, AbstractString} = nothing)::LincomResult
    pairs = Tuple{String, Float64}[(String(k), Float64(v)) for (k, v) in terms_in]
    return lincom(res, pairs; rhs = rhs, level = level, eform = eform, label = label)
end

function lincom(res,
                terms::AbstractVector{<:Tuple};
                rhs::Float64 = 0.0,
                level::Float64 = 95.0,
                eform::Bool = false,
                label::Union{Nothing, AbstractString} = nothing)::LincomResult
    varnames, b, V, df_r = _extract_bV(res)
    c = zeros(Float64, length(varnames))
    parts = String[]
    for (nm, w) in terms
        nm_s = String(nm)
        wf = Float64(w)
        idx = findfirst(==(nm_s), varnames)
        idx === nothing && error("variable '$nm_s' not found in model (available: $(join(varnames, ", ")))")
        c[idx] += wf
        push!(parts, wf == 1.0 ? nm_s : (wf == -1.0 ? "-$nm_s" : "$wf*$nm_s"))
    end
    est_raw = dot(c, b)
    se_raw = sqrt(max(dot(c, V * c), 0.0))
    stat = se_raw > 0.0 ? (est_raw - rhs) / se_raw : NaN
    use_t = isfinite(df_r) && df_r > 0.0
    p = use_t ? t_pvalue(stat, df_r) : normal_pvalue(stat)
    alpha_half = (100.0 - level) / 200.0
    q = use_t ? inv_t_upper(alpha_half, df_r) : _inv_normal_upper(alpha_half)
    if eform
        est = exp(est_raw)
        se = est * se_raw
        ci_lo = exp(est_raw - q * se_raw)
        ci_hi = exp(est_raw + q * se_raw)
    else
        est = est_raw
        se = se_raw
        ci_lo = est_raw - q * se_raw
        ci_hi = est_raw + q * se_raw
    end
    lbl = label === nothing ? join(parts, " + ") : String(label)
    return LincomResult(lbl, est, se, stat, p, ci_lo, ci_hi, level, eform, rhs, use_t ? df_r : Inf)
end

function lincom(res,
                expr::AbstractString;
                rhs::Float64 = 0.0,
                level::Float64 = 95.0,
                eform::Bool = false,
                label::Union{Nothing, AbstractString} = nothing)::LincomResult
    terms = _parse_lincom_expr(expr)
    lbl = label === nothing ? strip(expr) : label
    return lincom(res, terms; rhs = rhs, level = level, eform = eform, label = lbl)
end

"""
    wald_test(res, vars; q=nothing, label=nothing)
    wald_test(res, R::AbstractMatrix, q::AbstractVector; label=nothing)

Joint Wald test `H₀: Rβ = q` using the full variance-covariance matrix.
When `vars` is a vector of variable names (`Symbol`/`String`), tests that all listed
coefficients are jointly zero (equivalent to Stata's `test x1 x2 ...`).
Uses `chi2(df)` for `PPMLResult`/`BiasResult` and `F(df, df_r)` for `RegHDFEResult`.
"""
function wald_test(res,
                   R::AbstractMatrix{<:Real},
                   q::AbstractVector{<:Real} = zeros(Float64, size(R, 1));
                   label::AbstractString = "R*b = q")::WaldResult
    _, b, V, df_r = _extract_bV(res)
    Rf = Matrix{Float64}(R)
    qf = Vector{Float64}(q)
    @assert size(Rf, 2) == length(b) "R must have $(length(b)) columns"
    @assert size(Rf, 1) == length(qf) "R rows and q length must match"
    diff = Rf * b .- qf
    RVR = Rf * V * Rf'
    inv_RVR, kept = invsym_sweep(RVR)
    df = length(kept)
    if df == 0
        return WaldResult(String(label), NaN, 0, NaN, NaN, df_r)
    end
    chi2 = max(dot(diff, inv_RVR * diff), 0.0)
    if isfinite(df_r) && df_r > 0.0
        fstat = chi2 / df
        p = f_tail(fstat, df, df_r)
        return WaldResult(String(label), chi2, df, p, fstat, df_r)
    else
        p = chi2_tail(chi2, df)
        return WaldResult(String(label), chi2, df, p, NaN, Inf)
    end
end

function wald_test(res,
                   vars::AbstractVector;
                   q::Union{Nothing, AbstractVector{<:Real}} = nothing,
                   label::Union{Nothing, AbstractString} = nothing)::WaldResult
    varnames, b, _, _ = _extract_bV(res)
    vstrs = [String(v) for v in vars]
    R = zeros(Float64, length(vstrs), length(b))
    for (r, vn) in enumerate(vstrs)
        idx = findfirst(==(vn), varnames)
        idx === nothing && error("variable '$vn' not found in model")
        R[r, idx] = 1.0
    end
    qv = q === nothing ? zeros(Float64, length(vstrs)) : Float64.(q)
    lbl = label === nothing ? join(vstrs, " = ") * " = 0" : String(label)
    return wald_test(res, R, qv; label = lbl)
end

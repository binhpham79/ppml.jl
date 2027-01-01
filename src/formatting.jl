# Shared statistical & numeric formatting utilities used by report.jl, lincom.jl, and esttab.jl

# Acklam / Beasley-Springer-Moro rational approximation for upper normal tail quantile: P(Z > q) = p
function _inv_normal_upper(p::Float64)::Float64
    p == 0.025 && return 1.959963984540054
    p == 0.05  && return 1.6448536269514722
    p == 0.005 && return 2.5758293035489004
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    pp = 1.0 - p
    if pp < 0.02425
        q = sqrt(-2.0 * log(pp))
        return -(((((c[1]*q + c[2])*q + c[3])*q + c[4])*q + c[5])*q + c[6]) /
               ((((d[1]*q + d[2])*q + d[3])*q + d[4])*q + 1.0)
    elseif pp > 1.0 - 0.02425
        q = sqrt(-2.0 * log(1.0 - pp))
        return (((((c[1]*q + c[2])*q + c[3])*q + c[4])*q + c[5])*q + c[6]) /
               ((((d[1]*q + d[2])*q + d[3])*q + d[4])*q + 1.0)
    else
        q = pp - 0.5
        r = q * q
        return (((((a[1]*r + a[2])*r + a[3])*r + a[4])*r + a[5])*r + a[6]) * q /
               (((((b[1]*r + b[2])*r + b[3])*r + b[4])*r + b[5])*r + 1.0)
    end
end

const DEFAULT_STARLEVELS = [
    ("*"   => 0.10),
    ("**"  => 0.05),
    ("***" => 0.01),
]

"""
    _stars_from_p(p; starlevels=DEFAULT_STARLEVELS)

Returns significance stars for a two-sided p-value `p`.
`starlevels` is a vector of `symbol => threshold` pairs; the strictest satisfied
threshold (smallest threshold with `p < threshold`) wins.
"""
function _stars_from_p(p::Float64; starlevels::Vector{Pair{String, Float64}} = DEFAULT_STARLEVELS)::String
    (!isfinite(p) || isempty(starlevels)) && return ""
    best_sym = ""
    best_thr = Inf
    for (sym, thr) in starlevels
        if p < thr && thr <= best_thr
            best_sym = sym
            best_thr = thr
        end
    end
    return best_sym
end

# Legacy helper used by print_bias_results (default Stata cutoffs * p<0.10, ** p<0.05, *** p<0.01)
function _stars(z::Float64)::String
    p = normal_pvalue(z)
    return _stars_from_p(p)
end

"""
    fmt_fixed(x, digits; leading_zero=true, plus_sign=false)

Formats a real number with fixed decimal digits following publication `esttab`
conventions (`leading_zero=true` -> `0.0622`, `leading_zero=false` -> `.0622`,
`plus_sign=true` -> `+0.0622`).
"""
function fmt_fixed(x::Real, digits::Int;
                   leading_zero::Bool = true,
                   plus_sign::Bool = false)::String
    xf = Float64(x)
    !isfinite(xf) && return isnan(xf) ? "." : (xf > 0 ? "+Inf" : "-Inf")
    # Avoid negative zero after rounding (e.g. -0.0000)
    scale = 10.0^digits
    xr = round(xf * scale) / scale
    if xr == 0.0
        xr = 0.0
    end
    fmt = Printf.Format("%." * string(digits) * "f")
    s = Printf.format(fmt, xr)
    if plus_sign && xr > 0.0 && !startswith(s, "+")
        s = "+" * s
    end
    if !leading_zero
        s = replace(s, r"^([+\-]?)0\." => s"\1.")
    end
    return s
end

# Format an integer-like count with thousands commas (e.g., 116640 -> "116,640")
function fmt_int_commas(x::Real)::String
    !isfinite(Float64(x)) && return "."
    if isinteger(Float64(x))
        return fmt_commas(Int(round(Float64(x))))
    end
    return @sprintf("%.1f", Float64(x))
end

# Display width helper (counts Unicode code points instead of UTF-8 bytes)
@inline dispwidth(s::AbstractString)::Int = length(s)

# Left- and right-padding using Unicode character width (safe for ×, –, ─, Vietnamese diacritics)
function rpad_disp(s::AbstractString, w::Int)::String
    dw = dispwidth(s)
    return dw >= w ? String(s) : String(s) * repeat(" ", w - dw)
end

function lpad_disp(s::AbstractString, w::Int)::String
    dw = dispwidth(s)
    return dw >= w ? String(s) : repeat(" ", w - dw) * String(s)
end

function cpad_disp(s::AbstractString, w::Int)::String
    dw = dispwidth(s)
    dw >= w && return String(s)
    pad = w - dw
    left = pad ÷ 2
    right = pad - left
    return repeat(" ", left) * String(s) * repeat(" ", right)
end

# Wrap an auxiliary statistic string with brackets
function wrap_brackets(s::AbstractString, brackets::Symbol)::String
    if brackets == :paren
        return "(" * s * ")"
    elseif brackets == :square
        return "[" * s * "]"
    elseif brackets == :none
        return String(s)
    else
        error("unsupported brackets style: :$brackets (use :paren, :square, or :none)")
    end
end

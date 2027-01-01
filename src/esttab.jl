# Publication-quality multi-model table builder matching Stata's `esttab` (v2.0.6, Ben Jann)
# Separate from src/report.jl (which formats single-model console output).

"""
    EstStore

Ordered container for storing named estimation results (`PPMLResult`, `BiasResult`,
`RegHDFEResult`, `ETWFEResult`, or `ETWFEAgg`), mirroring Stata's `eststo` / `estclear` workflow.
"""
mutable struct EstStore
    names::Vector{String}
    models::Vector{Union{PPMLResult, BiasResult, RegHDFEResult, ETWFEResult, ETWFEAgg}}
end

EstStore() = EstStore(String[], Union{PPMLResult, BiasResult, RegHDFEResult, ETWFEResult, ETWFEAgg}[])

Base.length(s::EstStore) = length(s.models)
Base.isempty(s::EstStore) = isempty(s.models)
Base.keys(s::EstStore) = copy(s.names)
function Base.getindex(s::EstStore, name::AbstractString)
    idx = findfirst(==(String(name)), s.names)
    idx === nothing && throw(KeyError(name))
    return s.models[idx]
end
Base.getindex(s::EstStore, i::Integer) = s.models[i]

"""
    eststo!(store::EstStore, res; name=nothing)

Stores a `PPMLResult`, `BiasResult`, `RegHDFEResult`, `ETWFEResult`, or `ETWFEAgg` into `store`.
If `name` already exists, it replaces the stored model in place.
"""
function eststo!(store::EstStore, res::Union{PPMLResult, BiasResult, RegHDFEResult, ETWFEResult, ETWFEAgg};
                 name::Union{Nothing, AbstractString} = nothing)
    nm = name === nothing ? "($(length(store.models) + 1))" : String(name)
    idx = findfirst(==(nm), store.names)
    if idx !== nothing
        store.models[idx] = res
    else
        push!(store.names, nm)
        push!(store.models, res)
    end
    return store
end

"""
    estclear!(store::EstStore)

Removes all models from `store`.
"""
function estclear!(store::EstStore)
    empty!(store.names)
    empty!(store.models)
    return store
end

# --------------------------------------------------------------------------
# Internal IR types
# --------------------------------------------------------------------------
struct CoefCell
    present::Bool
    omitted::Bool
    b::Float64
    se::Float64
    z::Float64
    p::Float64
    num_str::String      # formatted coefficient without stars
    star_str::String     # raw stars ("*", "**", "***", or "")
    aux_str::String      # formatted auxiliary stat (with brackets unless plain)
end

const EMPTY_COEF_CELL = CoefCell(false, false, NaN, NaN, NaN, NaN, "", "", "")

struct CoefRow
    varname::String
    label::String
    cells::Vector{CoefCell}
end

struct ExtraRow
    label::String
    main_nums::Vector{String}
    main_stars::Vector{String}
    aux_cells::Vector{String}
    has_aux::Bool
end

struct StatRow
    key::Symbol
    label::String
    vals::Vector{String}
end

struct NumericRow
    model_idx::Int
    model_title::String
    depvar::String
    varname::String
    label::String
    b::Float64
    se::Float64
    z::Float64
    p::Float64
    omitted::Bool
    nobs::Float64
    n_clust::Float64
    r2_p::Float64
    ll::Float64
    deviance::Float64
end

"""
    RegTable

Backend-independent representation of a multi-model regression table produced by `esttab`.
Can be displayed directly in the REPL, re-exported to any Stata `esttab` format via
`esttab(tbl; using_file = "...", ...)`, or stacked via `esttab_panels([tbl1, tbl2]; ...)`.
"""
struct RegTable
    title::String
    panel_label::String
    mtitles::Vector{String}
    mgroups::Vector{Tuple{String, UnitRange{Int}}}
    depvars::Vector{String}
    show_depvars::Bool
    numbers::Bool
    layout::Symbol
    gaps::Bool
    plain::Bool
    star::Bool
    starlevels::Vector{Pair{String, Float64}}
    aux::Symbol
    brackets::Symbol
    level::Float64
    eform_any::Bool
    label_mode::Bool
    auto_note_text::String
    coef_rows::Vector{CoefRow}
    extra_rows::Vector{ExtraRow}
    fe_rows::Vector{Tuple{String, Vector{String}}}
    stat_rows::Vector{StatRow}
    notes::Vector{String}
    show_starlegend::Bool
    numeric_rows::Vector{NumericRow}
end

# Normalized single-model column snapshot
struct _ModelCol
    depvar::String
    varnames::Vector{String}
    coef::Vector{Float64}
    se::Vector{Float64}
    omitted::BitVector
    absvars::Vector{String}
    stats::Dict{Symbol, Any}
    is_bias::Bool
    df_resid::Float64
    default_title::String
end

function _normalize_model(m::PPMLResult, idx::Int)::_ModelCol
    st = Dict{Symbol, Any}(
        :N              => m.nobs,
        :N_full         => m.n_full,
        :N_clust        => m.n_clust === nothing ? NaN : Float64(m.n_clust),
        :n_clust        => m.n_clust === nothing ? NaN : Float64(m.n_clust),
        :r2_p           => m.r2_p,
        :pr2            => m.r2_p,
        :pseudo_r2      => m.r2_p,
        :ll             => m.ll,
        :ll_0           => m.ll_0,
        :deviance       => m.deviance,
        :chi2           => m.chi2,
        :p_chi2         => isnan(m.chi2) ? NaN : chi2_tail(m.chi2, m.df_m),
        :df_m           => m.df_m,
        :df_resid       => m.df_resid,
        :df_a           => m.df_a,
        :rank           => m.rank,
        :num_singletons => m.num_singletons,
        :num_separated  => m.num_separated,
        :iterations     => m.iterations,
        :subiterations  => m.subiterations,
        :vcetype        => m.vcetype == :cluster ? "Clustered" : "Robust",
        :cluster        => isempty(m.clustervars) ? "Robust" : join(m.clustervars, " "),
    )
    abs_clean = m.noabsorb ? String[] : copy(m.absvars)
    return _ModelCol(m.depvar, copy(m.varnames), copy(m.coef), copy(m.se), copy(m.omitted),
                     abs_clean, st, false, Inf, m.depvar)
end

function _normalize_model(m::RegHDFEResult, idx::Int)::_ModelCol
    pF = (isfinite(m.F) && m.df_m > 0 && m.df_resid > 0) ? f_tail(m.F, m.df_m, m.df_resid) : NaN
    vce_str = m.vcetype == :cluster ? "Clustered" : (m.vcetype == :robust ? "Robust" : "OLS")
    cl_str = isempty(m.clustervars) ? (m.vcetype == :robust ? "Robust" : "Unadjusted") : join(m.clustervars, " ")
    st = Dict{Symbol, Any}(
        :N              => m.nobs,
        :N_full         => m.n_full,
        :N_clust        => m.n_clust === nothing ? NaN : Float64(m.n_clust),
        :n_clust        => m.n_clust === nothing ? NaN : Float64(m.n_clust),
        :r2             => m.r2,
        :r2_a           => m.r2_a,
        :ar2            => m.r2_a,
        :r2_within      => m.r2_within,
        :r2_a_within    => m.r2_a_within,
        :rmse           => m.rmse,
        :rss            => m.rss,
        :tss            => m.tss,
        :tss_within     => m.tss_within,
        :F              => m.F,
        :p_F            => pF,
        :ll             => m.ll,
        :ll_0           => m.ll_0,
        :df_m           => m.df_m,
        :df_resid       => m.df_resid,
        :df_a           => m.df_a,
        :rank           => m.rank,
        :num_singletons => m.num_singletons,
        :iterations     => m.iterations,
        :vcetype        => vce_str,
        :cluster        => cl_str,
    )
    abs_clean = m.noabsorb ? String[] : copy(m.absvars)
    return _ModelCol(m.depvar, copy(m.varnames), copy(m.coef), copy(m.se), copy(m.omitted),
                     abs_clean, st, false, m.df_resid, m.depvar)
end

function _normalize_model(m::BiasResult, idx::Int)::_ModelCol
    b = m.adj_beta !== nothing ? copy(m.adj_beta) : copy(m.bias)
    se = m.se !== nothing ? copy(m.se) : copy(m.orig_se)
    abs_clean = m.twoway ? ["$(m.i_name)#$(m.t_name)", "$(m.j_name)#$(m.t_name)"] :
                           ["$(m.i_name)#$(m.t_name)", "$(m.j_name)#$(m.t_name)", "$(m.i_name)#$(m.j_name)"]
    st = Dict{Symbol, Any}(
        :N              => Float64(m.n_obs),
        :N_full         => Float64(m.n_obs),
        :N_clust        => Float64(m.n_panels),
        :n_clust        => Float64(m.n_panels),
        :r2_p           => NaN,
        :pr2            => NaN,
        :pseudo_r2      => NaN,
        :ll             => NaN,
        :ll_0           => NaN,
        :deviance       => NaN,
        :chi2           => NaN,
        :p_chi2         => NaN,
        :df_m           => length(m.xvars),
        :df_resid       => NaN,
        :df_a           => NaN,
        :rank           => length(m.xvars),
        :num_singletons => 0,
        :num_separated  => 0,
        :iterations     => 0,
        :subiterations  => 0,
        :vcetype        => m.twoway ? "WZ 2-way" : (m.approx ? "WZ 3-way (approx)" : "WZ 3-way (exact)"),
        :cluster        => m.n_t == 1 ? "Robust (WZ)" : "Pair (WZ)",
    )
    return _ModelCol(m.depvar, copy(m.xvars), b, se, falses(length(m.xvars)),
                     abs_clean, st, true, Inf, m.twoway ? "WZ 2-way" : "WZ Bias-Corr")
end

function _normalize_model(m::ETWFEAgg, idx::Int)::_ModelCol
    varnames = [r.label for r in m.rows]
    b = [r.estimate for r in m.rows]
    se = [r.se for r in m.rows]
    omitted = BitVector(r.is_ref for r in m.rows)
    st = Dict{Symbol, Any}(
        :N       => m.nobs,
        :N_clust => m.n_clust === nothing ? NaN : Float64(m.n_clust),
        :n_clust => m.n_clust === nothing ? NaN : Float64(m.n_clust),
        :r2_p    => NaN,
        :pr2     => NaN,
        :vcetype => "ETWFE ($(m.kind))",
        :cluster => isempty(m.clustervars) ? "Robust" : join(m.clustervars, " "),
    )
    if m.pretrend_test !== nothing
        st[:chi2] = m.pretrend_test.chi2
        st[:p_chi2] = m.pretrend_test.p
    end
    title = m.kind == :simple ? "ETWFE ATT" : "ETWFE ($(m.kind))"
    return _ModelCol(m.depvar, varnames, b, se, omitted, copy(m.absvars), st, false, Inf, title)
end

function _normalize_model(m::ETWFEResult, idx::Int)::_ModelCol
    return _normalize_model(aggregate(m, :simple), idx)
end

# Stata esttab default star levels (Ben Jann esttab.ado v2.0.6)
const STATA_ESTTAB_STARLEVELS = [
    ("*"   => 0.05),
    ("**"  => 0.01),
    ("***" => 0.001),
]

const STATA_SHORT_STAT_LABELS = Dict{Symbol, String}(
    :N              => "N",
    :N_full         => "N_full",
    :N_clust        => "N_clust",
    :n_clust        => "N_clust",
    :r2_p           => "pseudo R-sq",
    :pr2            => "pseudo R-sq",
    :pseudo_r2      => "pseudo R-sq",
    :r2             => "R-sq",
    :r2_a           => "adj. R-sq",
    :ar2            => "adj. R-sq",
    :r2_within      => "within R-sq",
    :r2_a_within    => "adj. within R-sq",
    :rmse           => "rmse",
    :rss            => "rss",
    :tss            => "tss",
    :tss_within     => "tss_within",
    :F              => "F",
    :p_F            => "p",
    :ll             => "ll",
    :ll_0           => "ll_0",
    :deviance       => "deviance",
    :chi2           => "chi2",
    :p_chi2         => "p",
    :df_m           => "df_m",
    :df_resid       => "df_r",
    :df_a           => "df_a",
    :rank           => "rank",
    :num_singletons => "num_singletons",
    :num_separated  => "num_separated",
    :iterations     => "ic",
    :subiterations  => "ic2",
    :vcetype        => "vcetype",
    :cluster        => "clustvar",
)

const STATA_LONG_STAT_LABELS = Dict{Symbol, String}(
    :N              => "Observations",
    :N_full         => "Full sample N",
    :N_clust        => "Clusters",
    :n_clust        => "Clusters",
    :r2_p           => "Pseudo R-squared",
    :pr2            => "Pseudo R-squared",
    :pseudo_r2      => "Pseudo R-squared",
    :r2             => "R-squared",
    :r2_a           => "Adjusted R-squared",
    :ar2            => "Adjusted R-squared",
    :r2_within      => "Within R-squared",
    :r2_a_within    => "Adj. within R-squared",
    :rmse           => "Root MSE",
    :rss            => "RSS",
    :tss            => "TSS",
    :tss_within     => "Within TSS",
    :F              => "F-statistic",
    :p_F            => "Prob > F",
    :ll             => "Log pseudolikelihood",
    :ll_0           => "Null log-likelihood",
    :deviance       => "Deviance",
    :chi2           => "Wald chi2",
    :p_chi2         => "Prob > chi2",
    :df_m           => "Model df",
    :df_resid       => "Residual df",
    :df_a           => "Absorbed FE df",
    :rank           => "Rank",
    :num_singletons => "Dropped singletons",
    :num_separated  => "Dropped separated",
    :iterations     => "IRLS iterations",
    :subiterations  => "HDFE sub-iterations",
    :vcetype        => "VCE type",
    :cluster        => "Cluster",
)

function _format_stat_val(k::Symbol, val, stat_digits::Dict{Symbol, Int};
                          leading_zero::Bool = true,
                          plain::Bool = false,
                          commas::Bool = false)::String
    val === nothing && return ""
    val isa AbstractString && return String(val)
    vf = Float64(val)
    !isfinite(vf) && return ""
    if k in (:N, :N_full, :N_clust, :n_clust, :df_m, :df_a, :rank,
             :num_singletons, :num_separated, :iterations, :subiterations)
        if commas
            return fmt_int_commas(vf)
        elseif isinteger(vf)
            return string(Int(round(vf)))
        else
            return @sprintf("%.1f", vf)
        end
    elseif k == :df_resid
        return isinteger(vf) ? (commas ? fmt_int_commas(vf) : string(Int(round(vf)))) :
               fmt_fixed(vf, 1; leading_zero = true)
    elseif k in (:r2_p, :pr2, :pseudo_r2, :r2, :r2_a, :ar2, :r2_within, :r2_a_within)
        d = get(stat_digits, k, plain ? 4 : 3)
        return fmt_fixed(vf, d; leading_zero = leading_zero)
    elseif k in (:p_chi2, :p_F)
        d = get(stat_digits, k, 4)
        return fmt_fixed(vf, d; leading_zero = leading_zero)
    elseif k in (:ll, :ll_0, :deviance, :chi2, :F, :rss, :tss, :tss_within)
        d = get(stat_digits, k, 2)
        return fmt_fixed(vf, d; leading_zero = true)
    elseif k == :rmse
        d = get(stat_digits, k, 4)
        return fmt_fixed(vf, d; leading_zero = leading_zero)
    else
        d = get(stat_digits, k, 4)
        return fmt_fixed(vf, d; leading_zero = leading_zero)
    end
end

function _matches_var(vname::String, pat)::Bool
    return pat isa Regex ? occursin(pat, vname) : vname == String(pat)
end

function _normalize_strdict(x)::Dict{String, String}
    d = Dict{String, String}()
    x === nothing && return d
    for (k, v) in x
        d[String(k)] = String(v)
    end
    return d
end

function _normalize_mgroups(mgroups, ncols::Int)::Vector{Tuple{String, UnitRange{Int}}}
    out = Tuple{String, UnitRange{Int}}[]
    mgroups === nothing && return out
    for (lbl, rng) in mgroups
        r = rng isa Integer ? (Int(rng):Int(rng)) : (first(rng):last(rng))
        if first(r) < 1 || last(r) > ncols
            error("mgroups range $r out of bounds for $ncols models")
        end
        push!(out, (String(lbl), r))
    end
    return out
end

function _build_coef_cell(b_raw::Float64, se_raw::Float64, omitted::Bool;
                          use_eform::Bool, b_digits::Int, se_digits::Int,
                          aux::Symbol, brackets::Symbol,
                          star::Bool, starlevels::Vector{Pair{String, Float64}},
                          level::Float64, leading_zero::Bool, plus_sign::Bool,
                          plain::Bool, df_resid::Float64 = Inf)::CoefCell
    if omitted
        return CoefCell(true, true, 0.0, 0.0, NaN, NaN, "0", "",
                        plain ? "omitted" : wrap_brackets("omitted", brackets))
    end
    z = se_raw > 0.0 ? b_raw / se_raw : NaN
    use_t = isfinite(df_resid) && df_resid > 0.0
    p = use_t ? t_pvalue(z, df_resid) : normal_pvalue(z)
    alpha_half = (100.0 - level) / 200.0
    q = use_t ? inv_t_upper(alpha_half, df_resid) : _inv_normal_upper(alpha_half)
    if use_eform
        b_disp = exp(b_raw)
        se_disp = b_disp * se_raw
        ci_lo = exp(b_raw - q * se_raw)
        ci_hi = exp(b_raw + q * se_raw)
        num_str = fmt_fixed(b_disp, b_digits; leading_zero = leading_zero, plus_sign = false)
    else
        b_disp = b_raw
        se_disp = se_raw
        ci_lo = b_raw - q * se_raw
        ci_hi = b_raw + q * se_raw
        num_str = fmt_fixed(b_disp, b_digits; leading_zero = leading_zero, plus_sign = plus_sign)
    end
    star_str = (star && !plain) ? _stars_from_p(p; starlevels = starlevels) : ""

    aux_inner = if aux == :se
        fmt_fixed(se_disp, se_digits; leading_zero = leading_zero, plus_sign = false)
    elseif aux == :z || aux == :t
        fmt_fixed(z, 2; leading_zero = leading_zero, plus_sign = false)
    elseif aux == :p
        fmt_fixed(p, se_digits; leading_zero = leading_zero, plus_sign = false)
    elseif aux == :ci
        fmt_fixed(ci_lo, b_digits; leading_zero = leading_zero, plus_sign = plus_sign) * ", " *
        fmt_fixed(ci_hi, b_digits; leading_zero = leading_zero, plus_sign = plus_sign)
    elseif aux == :none
        ""
    else
        error("unsupported aux statistic: :$aux (use :se, :z, :t, :p, :ci, or :none)")
    end
    aux_str = aux == :none ? "" : (plain ? aux_inner : wrap_brackets(aux_inner, brackets))
    return CoefCell(true, false, b_disp, se_disp, z, p, num_str, star_str, aux_str)
end

function _resolve_starlevels(starlevels)::Vector{Pair{String, Float64}}
    out = Pair{String, Float64}[]
    for (k, v) in starlevels
        push!(out, String(k) => Float64(v))
    end
    # Sort descending by threshold for legend display (matching Stata: * 0.05, ** 0.01, *** 0.001)
    sort!(out; by = p -> p.second, rev = true)
    return out
end

function _build_auto_note(eform_any::Bool, aux::Symbol, brackets::Symbol,
                          layout::Symbol, level::Float64)::String
    parts = String[]
    eform_any && push!(parts, "Exponentiated coefficients")
    aux_desc = if aux == :se
        "Standard errors"
    elseif aux == :t
        "t statistics"
    elseif aux == :z
        "z statistics"
    elseif aux == :p
        "p-values"
    elseif aux == :ci
        "$(Int(round(level)))% confidence intervals"
    else
        ""
    end
    if !isempty(aux_desc)
        loc_desc = if brackets == :paren
            " in parentheses"
        elseif brackets == :square
            " in brackets"
        else
            layout == :wide ? " in second column" : " in second row"
        end
        push!(parts, aux_desc * loc_desc)
    end
    return join(parts, "; ")
end

function _detect_format(using_file::Union{Nothing, AbstractString},
                        format::Union{Nothing, Symbol},
                        booktabs::Bool = false,
                        scsv::Bool = false)::Symbol
    if format !== nothing
        valid = (:text, :fixed, :tab, :tsv, :md, :markdown, :tex, :latex, :booktabs, :rtf, :html, :csv, :scsv)
        format in valid || error("unsupported format: :$format (use :fixed/:text, :tab, :csv, :scsv, :tex, :booktabs, :rtf, :html, :md)")
        format == :text && return :fixed
        format == :tsv && return :tab
        format == :markdown && return :md
        format == :latex && return booktabs ? :booktabs : :tex
        format == :tex && return booktabs ? :booktabs : :tex
        return format
    end
    using_file === nothing && return :fixed
    ext = lowercase(splitext(using_file)[2])
    if ext == ".tex"
        return booktabs ? :booktabs : :tex
    elseif ext == ".rtf"
        return :rtf
    elseif ext == ".md"
        return :md
    elseif ext == ".html" || ext == ".htm"
        return :html
    elseif ext == ".csv"
        return scsv ? :scsv : :csv
    elseif ext == ".tsv"
        return :tab
    elseif ext == ".txt"
        return :fixed
    end
    error("cannot infer format from extension '$ext'; pass format = :fixed | :tab | :csv | :scsv | :tex | :booktabs | :rtf | :html | :md")
end

"""
    esttab(models; kwargs...) -> RegTable
    esttab(store::EstStore; kwargs...) -> RegTable
    esttab(tbl::RegTable; using_file=nothing, format=nothing, booktabs=false, fragment=false, page=false, plain=false, scsv=false, csv_mode=:formatted, io=stdout) -> RegTable

Organizes one or more `PPMLResult`, `BiasResult`, or `RegHDFEResult` models into a
**Stata `esttab`-compatible** output table across all standard Stata formats so downstream
tools (Overleaf/LaTeX scripts, Word/RTF processors, Excel, R/Python CSV/TSV parsers, HTML
viewers) can consume Julia outputs identically to Stata's `esttab`.

Supported formats (auto-detected from `using_file` or set via `format = ...`):
- `:fixed` / `:text` (`.txt`) — Stata fixed-width console table
- `:tab` / `:tsv` (`.tsv`) — tab-delimited text
- `:csv` (`.csv`) — Excel-safe formula CSV (`="0.6807***"`), or standard CSV with `plain = true`, or tidy numeric table with `csv_mode = :numeric`
- `:scsv` — semicolon-delimited CSV (`;`)
- `:tex` (`.tex`) — Stata LaTeX (`\\hline\\hline`, `\\def\\sym#1`, `\\sym{***}`, `\\multicolumn`)
- `:booktabs` (`booktabs = true`) — Stata LaTeX booktabs (`\\toprule`, `\\midrule`, `\\bottomrule`, `\\addlinespace`)
- `:rtf` (`.rtf`) — Stata Microsoft Word RTF (`\\clbrdrt\\brdrw10\\brdrs`, `{\\super ***}`, `{\\i N}`)
- `:html` (`.html`) — Stata HTML (`<table border="0" width="*">`, `<sup>***</sup>`, `<i>N</i>`)
- `:md` (`.md`) — GitHub-flavored Markdown table

Key Stata-matching defaults:
- `starlevels = ["*" => 0.05, "**" => 0.01, "***" => 0.001]`
  (Note: for economics journals using 10%/5%/1%, always pass
   `starlevels = ["*" => 0.10, "**" => 0.05, "***" => 0.01]`.)
- `leading_zero = true`, `plus_sign = false`
- `b_digits = 4`, `se_digits = 4`, `aux = :se`, `brackets = :paren`, `layout = :stacked`
- `gaps = true` (pass `nogaps = true` or `gaps = false` to suppress)
- `stats = [:N, :r2_p]` (also supports `:r2`, `:ar2`, `:r2_within`, `:r2_a_within`, `:rmse`, `:F`, `:p_F`, `:N_clust`, `:ll`, `:deviance`, `:chi2`, `:df_a`, etc.)
- `plain = false`, `fragment = false`, `page = false`, `booktabs = false`, `label = false`
- `nonotes = false`, `noobs = false`, `numbers = true`, `show_depvars = true` (when `mtitles` omitted)
"""
function esttab(models_in::AbstractVector;
                title::AbstractString = "",
                panel_label::AbstractString = "",
                mtitles = nothing,
                mgroups = nothing,
                show_depvars::Union{Nothing, Bool} = nothing,
                numbers::Bool = true,
                keep = nothing,
                drop = nothing,
                order = nothing,
                rename = nothing,
                coeflabels = nothing,
                noconstant::Bool = false,
                label::Bool = false,
                b_digits::Int = 4,
                se_digits::Int = 4,
                aux::Symbol = :se,
                brackets::Symbol = :paren,
                layout::Symbol = :stacked,
                gaps::Bool = true,
                nogaps::Bool = false,
                star::Bool = true,
                starlevels = STATA_ESTTAB_STARLEVELS,
                eform = false,
                level::Float64 = 95.0,
                leading_zero::Bool = true,
                plus_sign::Bool = false,
                plain::Bool = false,
                addrows = nothing,
                fe_rows = nothing,
                stats = [:N, :r2_p],
                noobs::Bool = false,
                stat_labels = nothing,
                stat_digits = nothing,
                notes = nothing,
                nonotes::Bool = false,
                using_file::Union{Nothing, AbstractString} = nothing,
                format::Union{Nothing, Symbol} = nothing,
                booktabs::Bool = false,
                fragment::Bool = false,
                page::Bool = false,
                scsv::Bool = false,
                csv_mode::Symbol = :formatted,
                io::Union{Nothing, IO} = stdout,
                print_output::Bool = true)::RegTable
    isempty(models_in) && error("esttab requires at least one model")
    layout in (:stacked, :wide) || error("layout must be :stacked or :wide")
    csv_mode in (:formatted, :numeric) || error("csv_mode must be :formatted or :numeric")

    cols = _ModelCol[_normalize_model(m, i) for (i, m) in enumerate(models_in)]
    ncols = length(cols)

    # Follow Stata esttab: plain disables stars, gaps, parens, auto-notes;
    # when mtitles is omitted, show depvars (unless show_depvars=false)
    eff_gaps = plain ? false : (nogaps ? false : (layout == :stacked ? gaps : false))
    eff_star = plain ? false : star
    eff_brackets = plain ? :none : brackets
    eff_numbers = plain ? false : numbers
    eff_show_depvars = show_depvars === nothing ? (mtitles === nothing) : show_depvars

    col_titles = if mtitles === nothing
        [c.default_title for c in cols]
    else
        @assert length(mtitles) == ncols "mtitles length ($(length(mtitles))) must match number of models ($ncols)"
        String[String(t) for t in mtitles]
    end
    depvars = [c.depvar for c in cols]
    mgrp = _normalize_mgroups(mgroups, ncols)

    eform_vec = eform isa Bool ? fill(eform, ncols) :
                (length(eform) == ncols ? Bool[Bool(x) for x in eform] :
                 error("eform must be a Bool or a vector of length $ncols"))

    ren_map = _normalize_strdict(rename)
    lbl_map = _normalize_strdict(coeflabels)
    if label && !haskey(lbl_map, "_cons")
        lbl_map["_cons"] = "Constant"
    end
    sl_vec = _resolve_starlevels(starlevels)

    # Collect union of renamed variable names preserving first-seen order
    ordered_vars = String[]
    seen = Set{String}()
    col_maps = Vector{Dict{String, Int}}(undef, ncols)
    for (ci, c) in enumerate(cols)
        mp = Dict{String, Int}()
        for (vi, vn) in enumerate(c.varnames)
            rn = get(ren_map, vn, vn)
            mp[rn] = vi
            if !(rn in seen)
                push!(seen, rn)
                push!(ordered_vars, rn)
            end
        end
        col_maps[ci] = mp
    end

    # Apply keep / drop / noconstant; push _cons to end by default (matching Stata esttab)
    if keep !== nothing
        kpats = keep isa AbstractVector ? keep : [keep]
        ordered_vars = [v for v in ordered_vars if any(p -> _matches_var(v, p), kpats)]
    end
    if drop !== nothing
        dpats = drop isa AbstractVector ? drop : [drop]
        ordered_vars = [v for v in ordered_vars if !any(p -> _matches_var(v, p), dpats)]
    end
    if noconstant
        ordered_vars = [v for v in ordered_vars if v != "_cons"]
    elseif "_cons" in ordered_vars
        ordered_vars = vcat([v for v in ordered_vars if v != "_cons"], ["_cons"])
    end

    if order !== nothing
        opats = order isa AbstractVector ? order : [order]
        front = String[]
        used = Set{String}()
        for p in opats
            for v in ordered_vars
                if !(v in used) && _matches_var(v, p)
                    push!(front, v)
                    push!(used, v)
                end
            end
        end
        ordered_vars = vcat(front, [v for v in ordered_vars if !(v in used)])
    end

    # Build CoefRows & tidy NumericRows
    coef_rows = CoefRow[]
    numeric_rows = NumericRow[]
    for vn in ordered_vars
        lbl = get(lbl_map, vn, vn)
        cells = Vector{CoefCell}(undef, ncols)
        for ci in 1:ncols
            mp = col_maps[ci]
            if haskey(mp, vn)
                vi = mp[vn]
                c = cols[ci]
                cell = _build_coef_cell(
                    c.coef[vi], c.se[vi], c.omitted[vi];
                    use_eform = eform_vec[ci],
                    b_digits = b_digits, se_digits = se_digits,
                    aux = aux, brackets = eff_brackets,
                    star = eff_star, starlevels = sl_vec,
                    level = level, leading_zero = leading_zero, plus_sign = plus_sign,
                    plain = plain, df_resid = c.df_resid
                )
                cells[ci] = cell
                push!(numeric_rows, NumericRow(
                    ci, col_titles[ci], c.depvar, vn, lbl,
                    cell.b, cell.se, cell.z, cell.p, cell.omitted,
                    Float64(get(c.stats, :N, NaN)),
                    Float64(get(c.stats, :N_clust, NaN)),
                    Float64(get(c.stats, :r2_p, NaN)),
                    Float64(get(c.stats, :ll, NaN)),
                    Float64(get(c.stats, :deviance, NaN)),
                ))
            else
                cells[ci] = EMPTY_COEF_CELL
            end
        end
        push!(coef_rows, CoefRow(vn, lbl, cells))
    end

    # Extra rows (lincom, wald, custom)
    extra_rows = ExtraRow[]
    if addrows !== nothing
        for (lbl, row_vals) in addrows
            @assert length(row_vals) == ncols "addrows entry '$lbl' must have length $ncols"
            mnums = Vector{String}(undef, ncols)
            mstars = fill("", ncols)
            acells = fill("", ncols)
            any_aux = false
            for ci in 1:ncols
                v = row_vals[ci]
                if v === nothing
                    mnums[ci] = ""
                elseif v isa LincomResult
                    mnums[ci] = fmt_fixed(v.estimate, b_digits; leading_zero = leading_zero,
                                          plus_sign = v.eform ? false : plus_sign)
                    mstars[ci] = eff_star ? _stars_from_p(v.p; starlevels = sl_vec) : ""
                    if aux != :none
                        a_in = if aux == :se
                            fmt_fixed(v.se, se_digits; leading_zero = leading_zero)
                        elseif aux == :z || aux == :t
                            fmt_fixed(v.z, 2; leading_zero = leading_zero)
                        elseif aux == :p
                            fmt_fixed(v.p, se_digits; leading_zero = leading_zero)
                        elseif aux == :ci
                            fmt_fixed(v.ci_lo, b_digits; leading_zero = leading_zero, plus_sign = plus_sign) * ", " *
                            fmt_fixed(v.ci_hi, b_digits; leading_zero = leading_zero, plus_sign = plus_sign)
                        else
                            ""
                        end
                        acells[ci] = plain ? a_in : wrap_brackets(a_in, eff_brackets)
                        any_aux = true
                    end
                elseif v isa WaldResult
                    mnums[ci] = fmt_fixed(v.chi2, 2; leading_zero = true)
                    pstr = "p=" * fmt_fixed(v.p, 4; leading_zero = leading_zero)
                    acells[ci] = plain ? pstr : wrap_brackets(pstr, eff_brackets)
                    any_aux = true
                elseif v isa Real
                    mnums[ci] = fmt_fixed(Float64(v), b_digits; leading_zero = leading_zero, plus_sign = plus_sign)
                else
                    mnums[ci] = String(v)
                end
            end
            push!(extra_rows, ExtraRow(String(lbl), mnums, mstars, acells, any_aux))
        end
    end

    # FE indicator rows (only included when requested via fe_rows=:auto or explicit list)
    fe_out = Tuple{String, Vector{String}}[]
    if fe_rows === :auto
        all_fe = String[]
        seen_fe = Set{String}()
        for c in cols
            for av in c.absvars
                if !(av in seen_fe)
                    push!(seen_fe, av)
                    push!(all_fe, av)
                end
            end
        end
        for av in all_fe
            push!(fe_out, (av * " FE", [av in c.absvars ? "Yes" : "No" for c in cols]))
        end
    elseif fe_rows !== nothing
        for (lbl, spec) in fe_rows
            targets = spec isa AbstractVector ? String.(spec) : [String(spec)]
            push!(fe_out, (String(lbl), [any(t -> t in c.absvars, targets) ? "Yes" : "No" for c in cols]))
        end
    end

    # Footer stats rows
    sl_dict = copy(label ? STATA_LONG_STAT_LABELS : STATA_SHORT_STAT_LABELS)
    if stat_labels !== nothing
        for (k, v) in stat_labels
            sl_dict[Symbol(k)] = String(v)
        end
    end
    sd_dict = Dict{Symbol, Int}()
    if stat_digits !== nothing
        for (k, v) in stat_digits
            sd_dict[Symbol(k)] = Int(v)
        end
    end
    stat_out = StatRow[]
    if stats !== nothing
        for s_raw in stats
            sk = Symbol(s_raw)
            (noobs && sk == :N) && continue
            vals = [_format_stat_val(sk, get(c.stats, sk, nothing), sd_dict;
                                     leading_zero = leading_zero, plain = plain, commas = false)
                    for c in cols]
            if any(!isempty, vals)
                push!(stat_out, StatRow(sk, get(sl_dict, sk, String(sk)), vals))
            end
        end
    end

    # Notes & star legend (exact Stata esttab behavior)
    if nonotes || plain
        auto_note = ""
        notes_vec = String[]
        show_legend = false
    elseif notes === nothing
        auto_note = _build_auto_note(any(eform_vec), aux, eff_brackets, layout, level)
        notes_vec = String[]
        show_legend = eff_star && !isempty(sl_vec)
    else
        auto_note = ""
        notes_vec = String[String(n) for n in notes]
        show_legend = false
    end

    tbl = RegTable(
        String(title), String(panel_label),
        col_titles, mgrp, depvars, eff_show_depvars, eff_numbers, layout,
        eff_gaps, plain, eff_star, sl_vec, aux, eff_brackets, level,
        any(eform_vec), label, auto_note,
        coef_rows, extra_rows, fe_out, stat_out, notes_vec, show_legend,
        numeric_rows
    )

    _dispatch_output(tbl; using_file = using_file, format = format, booktabs = booktabs,
                     fragment = fragment, page = page, scsv = scsv,
                     csv_mode = csv_mode, io = io, print_output = print_output)
    return tbl
end

function esttab(store::EstStore; mtitles = nothing, kwargs...)::RegTable
    isempty(store) && error("EstStore is empty")
    titles = mtitles === nothing ? store.names : mtitles
    return esttab(store.models; mtitles = titles, kwargs...)
end

function esttab(tbl::RegTable;
                using_file::Union{Nothing, AbstractString} = nothing,
                format::Union{Nothing, Symbol} = nothing,
                booktabs::Bool = false,
                fragment::Bool = false,
                page::Bool = false,
                scsv::Bool = false,
                csv_mode::Symbol = :formatted,
                io::Union{Nothing, IO} = stdout,
                print_output::Bool = true)::RegTable
    _dispatch_output(tbl; using_file = using_file, format = format, booktabs = booktabs,
                     fragment = fragment, page = page, scsv = scsv,
                     csv_mode = csv_mode, io = io, print_output = print_output)
    return tbl
end

function _dispatch_output(tbl::RegTable;
                          using_file::Union{Nothing, AbstractString},
                          format::Union{Nothing, Symbol},
                          booktabs::Bool,
                          fragment::Bool,
                          page::Bool,
                          scsv::Bool,
                          csv_mode::Symbol,
                          io::Union{Nothing, IO},
                          print_output::Bool)
    if using_file !== nothing
        fmt = _detect_format(using_file, format, booktabs, scsv)
        txt = _render_table(tbl, fmt; fragment = fragment, page = page, csv_mode = csv_mode)
        open(using_file, "w") do fh
            write(fh, txt)
        end
    elseif print_output && io !== nothing
        fmt = _detect_format(nothing, format, booktabs, scsv)
        txt = _render_table(tbl, fmt; fragment = fragment, page = page, csv_mode = csv_mode)
        print(io, txt)
    end
end

"""
    esttab_panels(panels::AbstractVector{RegTable}; title="", notes=String[], using_file=nothing, format=nothing, booktabs=false, fragment=false, page=false, scsv=false, csv_mode=:formatted, io=stdout)

Vertically stacks multiple `RegTable`s into a single multi-panel publication table
(Panel A, Panel B, ...) in any Stata `esttab` format.
"""
function esttab_panels(panels::AbstractVector{RegTable};
                       title::AbstractString = "",
                       notes = String[],
                       using_file::Union{Nothing, AbstractString} = nothing,
                       format::Union{Nothing, Symbol} = nothing,
                       booktabs::Bool = false,
                       fragment::Bool = false,
                       page::Bool = false,
                       scsv::Bool = false,
                       csv_mode::Symbol = :formatted,
                       io::Union{Nothing, IO} = stdout,
                       print_output::Bool = true)::String
    isempty(panels) && error("esttab_panels requires at least one RegTable")
    notes_vec = String[String(n) for n in notes]
    fmt = _detect_format(using_file, format, booktabs, scsv)
    txt = _render_panels(panels, fmt; title = String(title), notes = notes_vec,
                         fragment = fragment, page = page, csv_mode = csv_mode)
    if using_file !== nothing
        open(using_file, "w") do fh
            write(fh, txt)
        end
    elseif print_output && io !== nothing
        print(io, txt)
    end
    return txt
end

Base.show(io::IO, tbl::RegTable) = print(io, _render_table(tbl, :fixed))

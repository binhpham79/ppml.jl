# Extended Three-Way Fixed Effects PPML (ETWFE-PPML)
# Adapts Wooldridge's (2023) heterogeneity-robust staggered DiD estimator into
# structural gravity models following Nagengast & Yotov (2025, AEJ: Applied Economics).
# Compatible with Stata's `jwdid ..., method(ppmlhdfe)` v2.21 / `jwdid_estat` v2.3.

"""
    ETWFECell

Metadata for a single cohort-time cell `(g, s)` in an `ETWFEResult`.
"""
struct ETWFECell
    varname::String
    g::Int
    s::Int
    e::Int                  # relative event time: s - g
    is_post::Bool           # s >= g - anticipation * gap
    n_raw::Int              # observations before PPML separation/singleton trimming
    n_est::Int              # observations in ppml.sample
    y_sum::Float64          # sum of outcome on estimation sample
    omitted::Bool           # true if zero-outcome cell, < min_cell_obs, or collinear/dropped by ppmlhdfe
    coef_idx::Int           # index in ppml.coef (0 if not passed to ppmlhdfe)
    het_coef_idx::Vector{Int} # indices of cohort-time-demeaned het_controls interactions in ppml.coef
end

"""
    ETWFEResult

Result of `etwfe_ppml(...)`, wrapping the fitted `PPMLResult` together with cohort/cell
metadata, counterfactual predictions `mu0`, and (when `control == :never`) the joint
pre-trend Wald test.
"""
struct ETWFEResult
    ppml::PPMLResult
    control::Symbol                 # :notyet or :never
    gap::Int                        # detected or supplied period spacing
    anticipation::Int               # number of anticipation gaps (0 = none, ref = -gap)
    reversals::Symbol
    cohorts::Vector{Int}
    periods::Vector{Int}
    ref_event::Int                  # -(anticipation + 1) * gap (used when control == :never)
    cells::Vector{ETWFECell}
    n_never_treated::Int
    n_already_treated::Int
    n_dropped_reversals::Int
    n_dropped_zero_cells::Int
    n_dropped_no_never_tail::Int
    no_never_treated::Bool
    controls::Vector{String}
    het_controls::Vector{String}
    pretrend_test::Union{Nothing, WaldResult}
    ivar_name::String
    tvar_name::String
    gvar_name::String
    exporter_name::String
    importer_name::String
    # Estimation-sample alignment vectors (length ppml.n_rows)
    obs_g::Vector{Int}              # 0 for never-treated / effective-control cohort
    obs_s::Vector{Int}
    obs_e::Vector{Int}              # typemin(Int) for never-treated
    obs_cell::Vector{Int}           # index into `cells` (0 if not in any cell)
    mu0::Vector{Float64}            # counterfactual exp(eta - delta_{g,s} - het_term)
    het_x_dm::Matrix{Float64}       # (n_rows × length(het_controls)) cell-demeaned covariates
    agg_weights::Union{Nothing, Vector{Float64}}
end

"""
    ETWFEAggRow

One row of an aggregated ETWFE table returned by `aggregate(res, ...)`.
"""
struct ETWFEAggRow
    label::String
    key::Any                        # nothing (:simple), Int (:event/:group/:calendar), Tuple{Int,Int} (:cell)
    estimate::Float64
    se::Float64
    z::Float64
    p::Float64
    ci_lo::Float64
    ci_hi::Float64
    n_obs::Int
    n_cells::Int
    weight_share::Float64
    is_ref::Bool
end

"""
    ETWFEAgg

Aggregated ETWFE estimates (`:simple`, `:event`, `:group`, `:calendar`, or `:cell`)
with full delta-method covariance matrix `vcov`.
"""
struct ETWFEAgg
    kind::Symbol
    scale::Symbol                   # :log, :pct_of_avg, :avg_pct, :level
    weighting::Symbol               # :obs, :equal, :cohort_equal, :baseline_trade, :custom
    pct100::Bool
    level::Float64
    depvar::String
    nobs::Float64
    n_clust::Union{Nothing, Int}
    rows::Vector{ETWFEAggRow}
    vcov::Matrix{Float64}
    pretrend_test::Union{Nothing, WaldResult}
    absvars::Vector{String}
    clustervars::Vector{String}
end

# --------------------------------------------------------------------------
# Internal helpers: integer validation, cohort derivation & cell checks
# --------------------------------------------------------------------------
function _to_int_vec(v, name::AbstractString)::Vector{Int}
    n = length(v)
    out = Vector{Int}(undef, n)
    @inbounds for i in 1:n
        x = v[i]
        (ismissing(x) || x === nothing) && error("$name contains missing values")
        if x isa Integer
            out[i] = Int(x)
        elseif x isa AbstractFloat
            (isfinite(x) && isinteger(x)) || error("$name must contain integer-valued periods (got $x at row $i)")
            out[i] = Int(round(x))
        else
            error("$name must be integer-valued (got $(typeof(x)) at row $i)")
        end
    end
    return out
end

function _is_never_val(x, never_values)::Bool
    (ismissing(x) || x === nothing) && return true
    if x isa AbstractFloat && isnan(x)
        return true
    end
    for nv in never_values
        if nv === missing
            continue
        elseif isequal(x, nv)
            return true
        end
    end
    return false
end

function _derive_cohorts(sub_df::AbstractDataFrame,
                         unit_codes::Vector{Int32},
                         G_units::Int,
                         t_vec::Vector{Int},
                         gvar::Union{Nothing, Symbol},
                         treat::Union{Nothing, Symbol};
                         reversals::Symbol,
                         never_values)
    n = length(t_vec)
    keep = trues(n)
    n_dropped_rev = 0

    # Group observation indices by unit sorted by time; verify uniqueness of (unit, t)
    unit_rows = [Int[] for _ in 1:G_units]
    @inbounds for i in 1:n
        push!(unit_rows[unit_codes[i]], i)
    end
    for u in 1:G_units
        rows = unit_rows[u]
        length(rows) <= 1 && continue
        sort!(rows; by = i -> t_vec[i])
        @inbounds for k in 2:length(rows)
            if t_vec[rows[k]] == t_vec[rows[k - 1]]
                error("duplicate panel observation detected for time period $(t_vec[rows[k]]) (unit index $u)")
            end
        end
    end

    g_obs = zeros(Int, n)
    if gvar !== nothing
        gv_col = sub_df[!, gvar]
        @inbounds for u in 1:G_units
            rows = unit_rows[u]
            isempty(rows) && continue
            gu = 0
            has_nonnever = false
            seen_never = false
            for i in rows
                x = gv_col[i]
                if _is_never_val(x, never_values)
                    seen_never = true
                else
                    gx = if x isa Integer
                        Int(x)
                    elseif x isa AbstractFloat && isfinite(x) && isinteger(x)
                        Int(round(x))
                    else
                        error("gvar column :$gvar must contain integer periods or never_values (got $x)")
                    end
                    if has_nonnever && gx != gu
                        error("gvar column :$gvar is not time-invariant within panel unit $u ($gu vs $gx)")
                    end
                    gu = gx
                    has_nonnever = true
                end
            end
            if has_nonnever && seen_never
                error("gvar column :$gvar mixes never-treated and treated values within panel unit $u")
            end
            for i in rows
                g_obs[i] = gu
            end
        end
    else
        # Derive cohort g from binary treatment indicator `treat`
        tr_col = sub_df[!, treat]
        rev_units = 0
        @inbounds for u in 1:G_units
            rows = unit_rows[u]
            isempty(rows) && continue
            first_on = 0
            first_off_after = 0
            for i in rows
                raw = tr_col[i]
                (ismissing(raw) || raw === nothing) && error("treat column :$treat contains missing values")
                tv = raw isa Bool ? Int(raw) : (raw isa Real && (raw == 0 || raw == 1) ? Int(raw) :
                     error("treat column :$treat must be binary 0/1 (got $raw at row $i)"))
                if tv == 1 && first_on == 0
                    first_on = t_vec[i]
                elseif tv == 0 && first_on != 0 && first_off_after == 0
                    first_off_after = t_vec[i]
                end
            end
            if first_off_after != 0
                rev_units += 1
                if reversals == :error
                    continue
                elseif reversals == :first_spell
                    for i in rows
                        if t_vec[i] >= first_off_after
                            keep[i] = false
                            n_dropped_rev += 1
                        end
                    end
                elseif reversals != :absorbing
                    error("unsupported reversals option: :$reversals (use :error, :absorbing, or :first_spell)")
                end
            end
            for i in rows
                g_obs[i] = first_on
            end
        end
        if rev_units > 0 && reversals == :error
            error("Detected treatment reversal (1 -> 0) in $rev_units panel unit(s). " *
                  "Pass reversals = :absorbing to keep first entry as absorbing, " *
                  "or reversals = :first_spell to drop post-exit observations.")
        end
    end
    return g_obs, keep, n_dropped_rev, unit_rows
end

"""
    etwfe_ppml(df::AbstractDataFrame, depvar::Symbol; ...) -> ETWFEResult

Fits the **Extended Three-Way Fixed Effects PPML (ETWFE-PPML)** staggered DiD estimator
of Wooldridge (2023) and Nagengast & Yotov (2025, *AEJ: Applied Economics* 17(1): 271–296)
using `ppmlhdfe`.

Provide either structural gravity identifiers (`exporter`, `importer`, `tvar`) — which
automatically absorb `exporter#tvar`, `importer#tvar`, `exporter#importer` and cluster by
directional pair `exporter#importer` — or a generic panel identifier (`ivar`, `tvar`) —
which absorbs `ivar` and `tvar` and clusters by `ivar` (matching Stata `jwdid`).

Treatment timing may be given via `gvar` (first-treated period; `0`/`missing` = never-treated)
or binary `treat` (automatically deriving `gvar` and checking for reversals).

Key options:
- `control = :notyet` (default, Wooldridge 2023 / `jwdid`) or `:never` (estimates pre-treatment leads & joint pre-trend test)
- `anticipation = 0`: number of pre-treatment gaps with potential anticipation (`ref_event = -(anticipation + 1) * gap`)
- `reversals = :error` | `:absorbing` | `:first_spell`
- `already_treated = :drop` | `:error`
- `controls = Symbol[]`: linear time-varying controls (not interacted with `D_{g,s}`)
- `het_controls = Symbol[]`: Wooldridge (2023) cell-demeaned controls interacted with `D_{g,s}` (plus `g#c.x` and `t#c.x`)
- `gap = nothing`: auto-detected minimum positive spacing across unique periods (supports 4-/5-year gravity intervals)
- All remaining keyword arguments (`tolerance`, `separation`, `keepsingletons`, `weights`, `weight_type`, `offset`, `exposure`, etc.) are forwarded to `ppmlhdfe`.
"""
function etwfe_ppml(df::AbstractDataFrame,
                    depvar::Symbol;
                    exporter::Union{Nothing, Symbol} = nothing,
                    importer::Union{Nothing, Symbol} = nothing,
                    ivar::Union{Nothing, Symbol} = nothing,
                    tvar::Symbol,
                    gvar::Union{Nothing, Symbol} = nothing,
                    treat::Union{Nothing, Symbol} = nothing,
                    absorb = nothing,
                    cluster = nothing,
                    controls::Vector{Symbol} = Symbol[],
                    het_controls::Vector{Symbol} = Symbol[],
                    control::Symbol = :notyet,
                    anticipation::Int = 0,
                    gap::Union{Nothing, Int} = nothing,
                    reversals::Symbol = :error,
                    already_treated::Symbol = :drop,
                    never_values = (0, missing),
                    weights::Union{Nothing, Symbol} = nothing,
                    weight_type::Symbol = :none,
                    offset::Union{Nothing, Symbol} = nothing,
                    exposure::Union{Nothing, Symbol} = nothing,
                    min_cell_obs::Int = 1,
                    tolerance::Float64 = 1e-8,
                    d::Bool = true,
                    verbose::Int = 0,
                    kwargs...)::ETWFEResult
    # Validate inputs
    is_gravity = exporter !== nothing || importer !== nothing
    if is_gravity && (exporter === nothing || importer === nothing)
        error("specify both exporter and importer for structural gravity, or use ivar for generic panels")
    end
    if !is_gravity && ivar === nothing
        error("must specify either (exporter, importer) or ivar")
    end
    if (gvar === nothing) == (treat === nothing)
        error("specify exactly one of gvar or treat")
    end
    control in (:notyet, :never) || error("control must be :notyet or :never (got :$control)")
    anticipation >= 0 || error("anticipation must be >= 0")
    already_treated in (:drop, :error) || error("already_treated must be :drop or :error")
    reversals in (:error, :absorbing, :first_spell) ||
        error("reversals must be :error, :absorbing, or :first_spell")

    # Collect required columns for missing-value filtering (never drop rows where gvar is in never_values!)
    req_cols = Symbol[depvar, tvar]
    is_gravity && (push!(req_cols, exporter); push!(req_cols, importer))
    !is_gravity && push!(req_cols, ivar)
    treat !== nothing && push!(req_cols, treat)
    append!(req_cols, controls)
    append!(req_cols, het_controls)
    weights !== nothing && push!(req_cols, weights)
    offset !== nothing && push!(req_cols, offset)
    exposure !== nothing && push!(req_cols, exposure)
    # Include user-supplied absorb/cluster columns
    req_cols = _collect_spec_cols(depvar, req_cols, absorb, cluster)
    # Note: do NOT dropmissing on gvar when missing encodes never-treated
    sub_df = dropmissing(df, req_cols)

    n0 = nrow(sub_df)
    n0 == 0 && error("No observations remain after dropping missing values")
    t_vec = _to_int_vec(sub_df[!, tvar], String(tvar))

    # Build unit identifier (directional pair for gravity, ivar for panel)
    unit_codes, G_units = if is_gravity
        encode_interaction([collect(sub_df[!, exporter]), collect(sub_df[!, importer])])
    else
        encode_ids(collect(sub_df[!, ivar]))
    end

    g_obs, keep_rev, n_dropped_rev, unit_rows = _derive_cohorts(
        sub_df, unit_codes, G_units, t_vec, gvar, treat;
        reversals = reversals, never_values = never_values
    )

    # Auto-detect period gap across positive g and t on kept rows (matches jwdid.ado)
    t_kept = t_vec[keep_rev]
    g_kept = g_obs[keep_rev]
    eff_gap = if gap === nothing
        pts = sort(unique(vcat(t_kept, filter(>(0), g_kept))))
        length(pts) >= 2 ? minimum(diff(pts)) : 1
    else
        gap >= 1 || error("gap must be >= 1")
        gap
    end
    eff_anti = anticipation * eff_gap
    ref_event = -(anticipation + 1) * eff_gap

    # Exclude always-treated units (min_t(u) >= g_u - eff_anti)
    keep_at = copy(keep_rev)
    n_already_treated = 0
    @inbounds for u in 1:G_units
        rows = [i for i in unit_rows[u] if keep_rev[i]]
        isempty(rows) && continue
        gu = g_obs[rows[1]]
        if gu > 0
            min_tu = minimum(t_vec[i] for i in rows)
            if min_tu >= gu - eff_anti
                if already_treated == :error
                    error("Already-treated unit detected (unit index $u, g=$gu, min_t=$min_tu, anticipation=$anticipation). " *
                          "Set already_treated = :drop to exclude.")
                end
                for i in rows
                    keep_at[i] = false
                    n_already_treated += 1
                end
            end
        end
    end

    idx_s = findall(keep_at)
    isempty(idx_s) && error("No observations remain after excluding always-treated / reversed observations")

    # Map future-treated cohorts (g > t_max) to never-treated (eff_g = 0)
    t_max = maximum(t_vec[i] for i in idx_s)
    eff_g_all = copy(g_obs)
    @inbounds for i in idx_s
        if eff_g_all[i] > t_max
            eff_g_all[i] = 0
        end
    end

    # Handle case with no never-treated units (matches jwdid.ado lines 283-291)
    has_never = any(eff_g_all[i] == 0 for i in idx_s)
    no_never_treated = false
    n_dropped_no_never_tail = 0
    if !has_never
        no_never_treated = true
        g_max = maximum(eff_g_all[i] for i in idx_s if eff_g_all[i] > 0)
        verbose >= 0 && @warn "No never-treated units found; dropping periods t >= $g_max and using cohort g=$g_max as control group (matching jwdid)."
        new_idx = Int[]
        for i in idx_s
            if t_vec[i] >= g_max
                n_dropped_no_never_tail += 1
            else
                if eff_g_all[i] == g_max
                    eff_g_all[i] = 0
                end
                push!(new_idx, i)
            end
        end
        idx_s = new_idx
        isempty(idx_s) && error("No observations remain after trimming tail for missing never-treated cohort")
    end

    # Subset DataFrame once to active DiD sample
    work_df = sub_df[idx_s, :]
    t_w = t_vec[idx_s]
    g_w = eff_g_all[idx_s]
    y_w = Float64.(work_df[!, depvar])
    n_w = length(idx_s)
    n_never = count(==(0), g_w)

    periods = sort(unique(t_w))
    raw_cohorts = sort(unique(filter(>(0), g_w)))

    # Index cells (g, s) present in work_df
    cell_obs_map = Dict{Tuple{Int, Int}, Vector{Int}}()
    @inbounds for i in 1:n_w
        if g_w[i] > 0
            key = (g_w[i], t_w[i])
            vec = get!(cell_obs_map, key) do
                Int[]
            end
            push!(vec, i)
        end
    end

    # Decide which cells enter the regression and drop all-zero/undersized cells upfront
    cells = ETWFECell[]
    keep_rows = trues(n_w)
    n_dropped_zero = 0
    cell_col_vecs = Vector{Float64}[]
    cell_varnames = String[]
    obs_cell_w = zeros(Int, n_w)

    for g in raw_cohorts
        for s in periods
            rows = get(cell_obs_map, (g, s), nothing)
            rows === nothing && continue
            e = s - g
            is_post = (s >= g - eff_anti)
            include_cell = control == :notyet ? is_post : (e != ref_event)
            !include_cell && continue

            ys = 0.0
            @inbounds for i in rows
                ys += y_w[i]
            end
            vname = "_etwfe_g$(g)_t$(s)"
            if ys == 0.0 || length(rows) < min_cell_obs
                push!(cells, ETWFECell(vname, g, s, e, is_post, length(rows), 0, 0.0, true, 0, Int[]))
                n_dropped_zero += 1
                if ys == 0.0
                    # Complete separation: mu_{ij} = 0 on this cell
                    @inbounds for i in rows
                        keep_rows[i] = false
                    end
                end
            else
                col = zeros(Float64, n_w)
                @inbounds for i in rows
                    col[i] = 1.0
                end
                c_idx = length(cells) + 1
                @inbounds for i in rows
                    obs_cell_w[i] = c_idx
                end
                push!(cell_col_vecs, col)
                push!(cell_varnames, vname)
                push!(cells, ETWFECell(vname, g, s, e, is_post, length(rows), 0, 0.0, false, length(cell_varnames), Int[]))
            end
        end
    end

    isempty(cell_varnames) && error("No estimable cohort-time cells remain (all cells were empty, pre-only, or all-zero)")
    if n_dropped_zero > 0 && verbose >= 0
        println("(etwfe_ppml: dropped $n_dropped_zero all-zero or undersized cohort-time cell$(n_dropped_zero > 1 ? "s" : ""))")
    end

    # Apply upfront cell-separation mask
    final_w_idx = findall(keep_rows)
    if length(final_w_idx) < n_w
        work_df = work_df[final_w_idx, :]
        t_w = t_w[final_w_idx]
        g_w = g_w[final_w_idx]
        y_w = y_w[final_w_idx]
        obs_cell_w = obs_cell_w[final_w_idx]
        cell_col_vecs = [c[final_w_idx] for c in cell_col_vecs]
        n_w = length(final_w_idx)
    end

    # Build design matrix: [cell dummies..., controls..., (het_controls main + g#c.x + t#c.x + D_{g,s}#c.x_dm)...]
    X_cols = Vector{Float64}[]
    xnames = String[]
    append!(X_cols, cell_col_vecs)
    append!(xnames, cell_varnames)

    for cname in controls
        push!(X_cols, Float64.(work_df[!, cname]))
        push!(xnames, String(cname))
    end

    n_het = length(het_controls)
    het_x_dm_w = zeros(Float64, n_w, n_het)
    het_coef_map = [Int[] for _ in eachindex(cells)]
    if n_het > 0
        # Compute cell-level means of het_controls (matching jwdid's toabshere = group(g, t))
        cell_keys_w = [(g_w[i], t_w[i]) for i in 1:n_w]
        grp_sum = Dict{Tuple{Int, Int}, Vector{Float64}}()
        grp_cnt = Dict{Tuple{Int, Int}, Int}()
        for i in 1:n_w
            k = cell_keys_w[i]
            svec = get!(grp_sum, k) do
                zeros(Float64, n_het)
            end
            for r in 1:n_het
                svec[r] += Float64(work_df[i, het_controls[r]])
            end
            grp_cnt[k] = get(grp_cnt, k, 0) + 1
        end
        for i in 1:n_w
            k = cell_keys_w[i]
            cnt = grp_cnt[k]
            svec = grp_sum[k]
            for r in 1:n_het
                het_x_dm_w[i, r] = Float64(work_df[i, het_controls[r]]) - svec[r] / cnt
            end
        end

        # Main level + cohort & time interactions (collinear ones dropped automatically by ppmlhdfe)
        for r in 1:n_het
            xc = Float64.(work_df[!, het_controls[r]])
            xn = String(het_controls[r])
            push!(X_cols, xc); push!(xnames, xn)
            for g in raw_cohorts
                col = zeros(Float64, n_w)
                any_nz = false
                @inbounds for i in 1:n_w
                    if g_w[i] == g
                        col[i] = xc[i]
                        col[i] != 0.0 && (any_nz = true)
                    end
                end
                any_nz && (push!(X_cols, col); push!(xnames, "_etwfe_gx_g$(g)_$(xn)"))
            end
            for (ti, s) in enumerate(periods)
                ti == 1 && continue
                col = zeros(Float64, n_w)
                any_nz = false
                @inbounds for i in 1:n_w
                    if t_w[i] == s
                        col[i] = xc[i]
                        col[i] != 0.0 && (any_nz = true)
                    end
                end
                any_nz && (push!(X_cols, col); push!(xnames, "_etwfe_tx_t$(s)_$(xn)"))
            end
        end

        # Cell-specific demeaned covariate interactions D_{g,s} * (x - mean_{g,s}(x))
        for (ci, cell) in enumerate(cells)
            cell.coef_idx == 0 && continue
            for r in 1:n_het
                xn = String(het_controls[r])
                col = zeros(Float64, n_w)
                any_nz = false
                @inbounds for i in 1:n_w
                    if obs_cell_w[i] == ci
                        v = het_x_dm_w[i, r]
                        col[i] = v
                        v != 0.0 && (any_nz = true)
                    end
                end
                if any_nz
                    push!(X_cols, col)
                    push!(xnames, "$(cell.varname)_c_$(xn)")
                    push!(het_coef_map[ci], length(xnames))
                end
            end
        end
    end

    X_mat = isempty(X_cols) ? zeros(Float64, n_w, 0) : hcat(X_cols...)

    # Build absorb terms
    abs_terms = if absorb !== nothing
        at, _ = _resolve_absorb(work_df, absorb)
        at
    elseif is_gravity
        e_col = collect(work_df[!, exporter])
        i_col = collect(work_df[!, importer])
        t_col = t_w
        AbsorbTerm[
            AbsorbTerm([e_col, t_col]; name = "$(exporter)#$(tvar)", has_intercept = true),
            AbsorbTerm([i_col, t_col]; name = "$(importer)#$(tvar)", has_intercept = true),
            AbsorbTerm([e_col, i_col]; name = "$(exporter)#$(importer)", has_intercept = true),
        ]
    else
        AbsorbTerm[
            AbsorbTerm(collect(work_df[!, ivar]); name = String(ivar), has_intercept = true),
            AbsorbTerm(t_w; name = String(tvar), has_intercept = true),
        ]
    end

    # Build cluster vectors
    cl_vecs, cl_names = if cluster !== nothing
        cv, cn, _ = _resolve_cluster(work_df, cluster)
        cv, cn
    elseif is_gravity
        codes, _ = encode_interaction([collect(work_df[!, exporter]), collect(work_df[!, importer])])
        Vector[codes], ["$(exporter)#$(importer)"]
    else
        Vector[collect(work_df[!, ivar])], [String(ivar)]
    end

    w_vec = weights === nothing ? nothing : Float64.(work_df[!, weights])
    w_type = (weights !== nothing && weight_type == :none) ? :pweight : weight_type
    off_vec = offset === nothing ? nothing : Float64.(work_df[!, offset])
    exp_vec = exposure === nothing ? nothing : Float64.(work_df[!, exposure])

    # Run core PPMLHDFE (always d=true so eta/mu/mu0 are exact)
    res_ppml = ppmlhdfe(
        y_w, X_mat, abs_terms;
        depvar = String(depvar),
        xvars = xnames,
        offset = off_vec,
        exposure = exp_vec,
        weights = w_vec,
        weight_type = w_type,
        weight_var = weights === nothing ? "" : String(weights),
        cluster = cl_vecs,
        cluster_names = cl_names,
        tolerance = tolerance,
        d = true,
        verbose = verbose,
        kwargs...
    )

    # Align cell metadata & counterfactual predictions onto res_ppml.sample
    smp = res_ppml.sample
    n_est = length(smp)
    obs_g = g_w[smp]
    obs_s = t_w[smp]
    obs_e = [obs_g[i] > 0 ? (obs_s[i] - obs_g[i]) : typemin(Int) for i in 1:n_est]
    obs_cell = obs_cell_w[smp]
    het_x_dm = n_het > 0 ? het_x_dm_w[smp, :] : zeros(Float64, n_est, 0)

    cell_cnt_est = zeros(Int, length(cells))
    cell_ysum_est = zeros(Float64, length(cells))
    @inbounds for i in 1:n_est
        ci = obs_cell[i]
        if ci > 0
            cell_cnt_est[ci] += 1
            cell_ysum_est[ci] += res_ppml.y[i]
        end
    end

    updated_cells = ETWFECell[]
    for (ci, c) in enumerate(cells)
        is_omit = c.omitted || c.coef_idx == 0 || res_ppml.omitted[c.coef_idx] || cell_cnt_est[ci] == 0
        push!(updated_cells, ETWFECell(
            c.varname, c.g, c.s, c.e, c.is_post,
            c.n_raw, cell_cnt_est[ci], cell_ysum_est[ci],
            is_omit, c.coef_idx, het_coef_map[ci]
        ))
    end

    # Compute counterfactual mu0 = exp(eta - delta_{g,s} - het_term)
    mu0 = copy(res_ppml.mu)
    @inbounds for i in 1:n_est
        ci = obs_cell[i]
        if ci > 0
            c = updated_cells[ci]
            if !c.omitted
                idx_tr = res_ppml.coef[c.coef_idx]
                for (r, hidx) in enumerate(c.het_coef_idx)
                    if !res_ppml.omitted[hidx]
                        idx_tr += res_ppml.coef[hidx] * het_x_dm[i, r]
                    end
                end
                mu0[i] = exp(clamp(res_ppml.eta[i] - idx_tr, -700.0, 700.0))
            end
        end
    end

    # Joint pre-trend Wald test when control == :never
    pre_test = nothing
    if control == :never
        pre_vars = [c.varname for c in updated_cells if !c.is_post && !c.omitted]
        if !isempty(pre_vars)
            pre_test = wald_test(res_ppml, pre_vars; label = "Pre-trends (all leads = 0)")
        end
    end

    active_cohorts = sort(unique(c.g for c in updated_cells if !c.omitted && c.is_post))
    active_periods = sort(unique(obs_s))
    agg_w = w_vec === nothing ? nothing : w_vec[smp]

    return ETWFEResult(
        res_ppml, control, eff_gap, anticipation, reversals,
        active_cohorts, active_periods, ref_event, updated_cells,
        count(==(0), obs_g), n_already_treated, n_dropped_rev,
        n_dropped_zero, n_dropped_no_never_tail, no_never_treated,
        String.(controls), String.(het_controls), pre_test,
        is_gravity ? "" : String(ivar), String(tvar),
        gvar === nothing ? (treat === nothing ? "" : String(treat)) : String(gvar),
        is_gravity ? String(exporter) : "",
        is_gravity ? String(importer) : "",
        obs_g, obs_s, obs_e, obs_cell, mu0, het_x_dm, agg_w
    )
end

# --------------------------------------------------------------------------
# Aggregations (simple, event, group, calendar, cell) with delta-method SEs
# --------------------------------------------------------------------------
function _cell_raw_weight(c::ETWFECell, ci::Int, res::ETWFEResult,
                          weighting::Symbol, custom_w, cell_obs_idx::Vector{Vector{Int}})::Float64
    if weighting == :obs
        if res.agg_weights === nothing
            return Float64(c.n_est)
        else
            s = 0.0
            @inbounds for i in cell_obs_idx[ci]
                s += res.agg_weights[i]
            end
            return s
        end
    elseif weighting == :equal || weighting == :cohort_equal
        return 1.0
    elseif weighting == :baseline_trade
        s = 0.0
        @inbounds for i in cell_obs_idx[ci]
            wi = res.agg_weights === nothing ? 1.0 : res.agg_weights[i]
            s += wi * res.mu0[i]
        end
        return s
    elseif weighting == :custom
        if custom_w isa AbstractDict
            return Float64(get(custom_w, (c.g, c.s), 0.0))
        else
            s = 0.0
            @inbounds for i in cell_obs_idx[ci]
                s += Float64(custom_w[i])
            end
            return s
        end
    else
        error("unsupported weights option: :$weighting (use :obs, :equal, :cohort_equal, :baseline_trade, or a Dict/Vector)")
    end
end

"""
    aggregate(res::ETWFEResult, kind::Symbol = :simple;
              scale = :log, weights = :obs, window = nothing,
              post_only = nothing, level = 95.0, pct100 = false) -> ETWFEAgg

Aggregates cohort-time ETWFE estimates into summary ATTs with analytical delta-method
standard errors computed from the full clustered covariance matrix `res.ppml.vcov`.

`kind`:
- `:simple`   — overall post-treatment ATT
- `:event`    — dynamic event-study path by relative time `e = s - g`
- `:group`    — cohort-specific ATT for each cohort `g`
- `:calendar` — calendar-time ATT for each period `s`
- `:cell`     — all individual cohort-time cells `(g, s)`

`scale`:
- `:log` *(default)* — linear index / semi-elasticity `∑ w_{gs} δ_{gs}` (matches `jwdid`'s `scale(index)`)
- `:pct_of_avg` — `exp(∑ w_{gs} δ_{gs}) - 1` (delta-method gradient `exp(θ) * w`)
- `:avg_pct`    — `∑ w_{gs} (exp(δ_{gs}) - 1)` (avoids Jensen's inequality under heterogeneity)
- `:level`      — additive ASF level ATT `E[μ(1) - μ(0)]` (matches `jwdid`'s `scale(response)`)

`weights`: `:obs` (default), `:equal`, `:cohort_equal`, `:baseline_trade`, a `Dict((g,s) => w)`, or a length-`n_rows` `Vector`.
"""
function aggregate(res::ETWFEResult,
                   kind::Symbol = :simple;
                   scale::Symbol = :log,
                   weights = :obs,
                   window::Union{Nothing, Tuple{Int, Int}} = nothing,
                   post_only::Union{Nothing, Bool} = nothing,
                   level::Float64 = 95.0,
                   pct100::Bool = false)::ETWFEAgg
    kind in (:simple, :event, :group, :calendar, :cell) ||
        error("kind must be :simple, :event, :group, :calendar, or :cell (got :$kind)")
    scale in (:log, :pct_of_avg, :avg_pct, :level) ||
        error("scale must be :log, :pct_of_avg, :avg_pct, or :level (got :$scale)")

    w_sym, custom_w = if weights isa Symbol
        (weights, nothing)
    elseif weights isa AbstractDict || weights isa AbstractVector
        if weights isa AbstractVector && length(weights) != res.ppml.n_rows
            error("custom weight vector length ($(length(weights))) must match res.ppml.n_rows ($(res.ppml.n_rows))")
        end
        (:custom, weights)
    else
        error("unsupported weights argument: $(typeof(weights))")
    end

    eff_post_only = post_only === nothing ? (kind in (:simple, :group, :calendar)) : post_only

    # Pre-index observation rows per cell
    ncells = length(res.cells)
    cell_obs_idx = [Int[] for _ in 1:ncells]
    @inbounds for i in 1:res.ppml.n_rows
        ci = res.obs_cell[i]
        ci > 0 && push!(cell_obs_idx[ci], i)
    end

    # Select eligible non-omitted cells and group them into buckets
    buckets = Pair{Any, Vector{Int}}[]
    bucket_map = Dict{Any, Int}()
    for (ci, c) in enumerate(res.cells)
        c.omitted && continue
        eff_post_only && !c.is_post && continue
        if window !== nothing && !(window[1] <= c.e <= window[2])
            continue
        end
        bkey = if kind == :simple
            nothing
        elseif kind == :event
            c.e
        elseif kind == :group
            c.g
        elseif kind == :calendar
            c.s
        else
            (c.g, c.s)
        end
        if haskey(bucket_map, bkey)
            push!(buckets[bucket_map[bkey]].second, ci)
        else
            push!(buckets, bkey => [ci])
            bucket_map[bkey] = length(buckets)
        end
    end

    # Sort buckets deterministically
    if kind == :event || kind == :group || kind == :calendar
        sort!(buckets; by = p -> p.first)
    elseif kind == :cell
        sort!(buckets; by = p -> p.first)
    end

    # Insert reference event row when control == :never
    ref_insert_key = (kind == :event && res.control == :never &&
                      (window === nothing || (window[1] <= res.ref_event <= window[2]))) ?
                     res.ref_event : nothing
    entries = Vector{Tuple{Any, Vector{Int}, Bool}}()
    ref_inserted = false
    for (bkey, cidxs) in buckets
        if ref_insert_key !== nothing && !ref_inserted && bkey > ref_insert_key
            push!(entries, (ref_insert_key, Int[], true))
            ref_inserted = true
        end
        push!(entries, (bkey, cidxs, false))
    end
    if ref_insert_key !== nothing && !ref_inserted
        push!(entries, (ref_insert_key, Int[], true))
    end

    # Compute raw weights & normalized weights per bucket
    m = length(entries)
    b_full = res.ppml.coef
    V_full = res.ppml.vcov
    p_dim = length(b_full)
    cons_idx = p_dim # _cons is always last in PPMLResult

    # Map linear control names to indices in ppml.coef for exact :level margins Jacobian
    ctrl_indices = Int[]
    for cn in res.controls
        idx = findfirst(==(cn), res.ppml.varnames)
        idx !== nothing && !res.ppml.omitted[idx] && push!(ctrl_indices, idx)
    end

    est_vec = zeros(Float64, m)
    J = zeros(Float64, m, p_dim)
    nobs_b = zeros(Int, m)
    ncells_b = zeros(Int, m)
    labels = Vector{String}(undef, m)
    is_ref_vec = falses(m)
    tot_post_w = 0.0
    raw_bucket_w = zeros(Float64, m)

    # First pass: compute bucket weights
    bucket_cell_w = Vector{Vector{Float64}}(undef, m)
    for (bi, (bkey, cidxs, is_ref)) in enumerate(entries)
        is_ref_vec[bi] = is_ref
        labels[bi] = if kind == :simple
            "ATT"
        elseif kind == :event
            is_ref ? "e=$(bkey) (ref)" : (bkey >= 0 ? "e=+$bkey" : "e=$bkey")
        elseif kind == :group
            "g=$bkey"
        elseif kind == :calendar
            "t=$bkey"
        else
            "g=$(bkey[1]), t=$(bkey[2])"
        end
        is_ref && (bucket_cell_w[bi] = Float64[]; continue)

        rw = if w_sym == :cohort_equal
            coh_cells = Dict{Int, Vector{Int}}()
            for (pos, ci) in enumerate(cidxs)
                push!(get!(coh_cells, res.cells[ci].g, Int[]), pos)
            end
            out_w = zeros(Float64, length(cidxs))
            for (_, poss) in coh_cells
                obs_w = Float64[max(_cell_raw_weight(res.cells[cidxs[p]], cidxs[p], res, :obs, nothing, cell_obs_idx), 0.0) for p in poss]
                so = sum(obs_w)
                if so > 0.0
                    for (k, p) in enumerate(poss)
                        out_w[p] = (obs_w[k] / so) / length(coh_cells)
                    end
                else
                    for p in poss
                        out_w[p] = (1.0 / length(poss)) / length(coh_cells)
                    end
                end
            end
            out_w
        else
            Float64[max(_cell_raw_weight(res.cells[ci], ci, res, w_sym, custom_w, cell_obs_idx), 0.0) for ci in cidxs]
        end
        bucket_cell_w[bi] = rw
        sw = sum(rw)
        raw_bucket_w[bi] = sw
        if kind != :simple && !is_ref && (all(ci -> res.cells[ci].is_post, cidxs))
            tot_post_w += sw
        end
        nobs_b[bi] = sum(res.cells[ci].n_est for ci in cidxs)
        ncells_b[bi] = length(cidxs)
    end

    # Second pass: compute estimates and delta-method Jacobian J
    mult = (pct100 && scale in (:pct_of_avg, :avg_pct)) ? 100.0 : 1.0
    for (bi, (bkey, cidxs, is_ref)) in enumerate(entries)
        is_ref && continue
        rw = bucket_cell_w[bi]
        sw = sum(rw)
        sw <= 0.0 && continue
        nw = rw ./ sw

        if scale == :log
            theta = 0.0
            for (pos, ci) in enumerate(cidxs)
                idx_c = res.cells[ci].coef_idx
                theta += nw[pos] * b_full[idx_c]
                J[bi, idx_c] += nw[pos]
            end
            est_vec[bi] = theta
        elseif scale == :pct_of_avg
            theta = 0.0
            for (pos, ci) in enumerate(cidxs)
                idx_c = res.cells[ci].coef_idx
                theta += nw[pos] * b_full[idx_c]
            end
            eth = exp(theta)
            est_vec[bi] = mult * (eth - 1.0)
            for (pos, ci) in enumerate(cidxs)
                idx_c = res.cells[ci].coef_idx
                J[bi, idx_c] += mult * eth * nw[pos]
            end
        elseif scale == :avg_pct
            val = 0.0
            for (pos, ci) in enumerate(cidxs)
                idx_c = res.cells[ci].coef_idx
                ec = exp(b_full[idx_c])
                val += nw[pos] * (ec - 1.0)
                J[bi, idx_c] += mult * nw[pos] * ec
            end
            est_vec[bi] = mult * val
        else # :level — exact ASF conditional expectation difference E[μ(1) - μ(0)]
            w_tot = 0.0
            diff_sum = 0.0
            for (pos, ci) in enumerate(cidxs)
                c = res.cells[ci]
                c_obs_w = sum((res.agg_weights === nothing ? 1.0 : res.agg_weights[i]) for i in cell_obs_idx[ci]; init = 0.0)
                for i in cell_obs_idx[ci]
                    wi = if w_sym == :custom && custom_w isa AbstractVector
                        Float64(custom_w[i])
                    elseif w_sym == :custom && custom_w isa AbstractDict
                        Float64(get(custom_w, (c.g, c.s), 0.0)) / max(c.n_est, 1)
                    elseif w_sym == :equal
                        1.0 / max(c.n_est, 1)
                    elseif w_sym == :cohort_equal
                        base_wi = res.agg_weights === nothing ? 1.0 : res.agg_weights[i]
                        c_obs_w > 0.0 ? (nw[pos] * base_wi / c_obs_w) : (nw[pos] / max(c.n_est, 1))
                    elseif w_sym == :baseline_trade
                        (res.agg_weights === nothing ? 1.0 : res.agg_weights[i]) * res.mu0[i]
                    else
                        res.agg_weights === nothing ? 1.0 : res.agg_weights[i]
                    end
                    mu1_i = res.ppml.mu[i]
                    mu0_i = res.mu0[i]
                    d_i = mu1_i - mu0_i
                    w_tot += wi
                    diff_sum += wi * d_i
                    J[bi, c.coef_idx] += wi * mu1_i
                    for (r, hidx) in enumerate(c.het_coef_idx)
                        if !res.ppml.omitted[hidx]
                            J[bi, hidx] += wi * mu1_i * res.het_x_dm[i, r]
                        end
                    end
                    J[bi, cons_idx] += wi * d_i
                    for cidx in ctrl_indices
                        J[bi, cidx] += wi * d_i * res.ppml.X[i, cidx]
                    end
                end
            end
            if w_tot > 0.0
                est_vec[bi] = diff_sum / w_tot
                @inbounds for col in 1:p_dim
                    J[bi, col] /= w_tot
                end
            end
        end
    end

    # Full delta-method covariance matrix
    V_agg = m > 0 ? (J * V_full * J') : zeros(Float64, 0, 0)
    @inbounds for j in 1:m, i in (j + 1):m
        v = 0.5 * (V_agg[i, j] + V_agg[j, i])
        V_agg[i, j] = v
        V_agg[j, i] = v
    end

    q = _inv_normal_upper((100.0 - level) / 200.0)
    rows = ETWFEAggRow[]
    for bi in 1:m
        if is_ref_vec[bi]
            push!(rows, ETWFEAggRow(labels[bi], entries[bi][1], 0.0, 0.0, NaN, NaN, 0.0, 0.0, 0, 0, 0.0, true))
        else
            est = est_vec[bi]
            se = sqrt(max(V_agg[bi, bi], 0.0))
            z = se > 0.0 ? est / se : NaN
            p = normal_pvalue(z)
            lo = est - q * se
            hi = est + q * se
            w_share = kind == :simple ? 1.0 : (tot_post_w > 0.0 ? raw_bucket_w[bi] / tot_post_w : 0.0)
            push!(rows, ETWFEAggRow(labels[bi], entries[bi][1], est, se, z, p, lo, hi,
                                    nobs_b[bi], ncells_b[bi], w_share, false))
        end
    end

    # Event-specific pre-trend test if window is restricted
    pre_test = if kind == :event && res.control == :never
        lead_idx = [bi for bi in 1:m if !is_ref_vec[bi] && entries[bi][1] < res.ref_event]
        if !isempty(lead_idx)
            b_pre = est_vec[lead_idx]
            V_pre = V_agg[lead_idx, lead_idx]
            inv_Vp, kept_p = invsym_sweep(V_pre)
            df_p = length(kept_p)
            if df_p > 0
                c2 = max(dot(b_pre, inv_Vp * b_pre), 0.0)
                WaldResult("Event pre-trends (leads < $(res.ref_event))", c2, df_p, chi2_tail(c2, df_p))
            else
                res.pretrend_test
            end
        else
            nothing
        end
    else
        res.pretrend_test
    end

    return ETWFEAgg(
        kind, scale, w_sym, pct100, level,
        res.ppml.depvar, res.ppml.nobs, res.ppml.n_clust,
        rows, V_agg, pre_test,
        copy(res.ppml.absvars), copy(res.ppml.clustervars)
    )
end

"""
    to_dataframe(agg::ETWFEAgg) -> DataFrame
    to_dataframe(res::ETWFEResult) -> DataFrame

Converts aggregated ETWFE results (or raw cohort-time cell metadata + estimates) into a
tidy `DataFrame` ready for plotting or CSV export.
"""
function to_dataframe(agg::ETWFEAgg)::DataFrame
    DataFrame(
        label        = [r.label for r in agg.rows],
        key          = [r.key for r in agg.rows],
        estimate     = [r.estimate for r in agg.rows],
        se           = [r.se for r in agg.rows],
        z            = [r.z for r in agg.rows],
        p            = [r.p for r in agg.rows],
        ci_lo        = [r.ci_lo for r in agg.rows],
        ci_hi        = [r.ci_hi for r in agg.rows],
        n_obs        = [r.n_obs for r in agg.rows],
        n_cells      = [r.n_cells for r in agg.rows],
        weight_share = [r.weight_share for r in agg.rows],
        is_ref       = [r.is_ref for r in agg.rows],
    )
end

function to_dataframe(res::ETWFEResult)::DataFrame
    DataFrame(
        varname = [c.varname for c in res.cells],
        g       = [c.g for c in res.cells],
        s       = [c.s for c in res.cells],
        e       = [c.e for c in res.cells],
        is_post = [c.is_post for c in res.cells],
        n_raw   = [c.n_raw for c in res.cells],
        n_est   = [c.n_est for c in res.cells],
        y_sum   = [c.y_sum for c in res.cells],
        omitted = [c.omitted for c in res.cells],
        coef    = [c.omitted || c.coef_idx == 0 ? NaN : res.ppml.coef[c.coef_idx] for c in res.cells],
        se      = [c.omitted || c.coef_idx == 0 ? NaN : res.ppml.se[c.coef_idx] for c in res.cells],
    )
end

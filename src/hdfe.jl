# High-Dimensional Fixed Effects (HDFE) engine mirroring reghdfe5.mata
# Supports:
# - Categorical & interacted fixed effects
# - Absorbed continuous slopes (i.fe#c.z, i.fe##c.z)
# - Singleton cascade + FE separation (sum y == 0)
# - Symmetric Kaczmarz, Kaczmarz, Cimmino transforms
# - Conjugate Gradient (Hestenes-Stiefel), Steepest Descent, Aitken, Hybrid accelerations
# - Optional 1-core mobility metadata initialization (`prune=true` for 2 intercept-only FEs; does not perform full graph reduction)
# - Exact absorbed DoF accounting (cluster nesting, pairwise/firstpair/none, continuous)
# - Alpha / FE recovery (store_alphas)

function build_factor(term::AbsorbTerm, rows::Vector{Int})::Factor
    ids_sub = [v[rows] for v in term.ids]
    levels, G = encode_interaction(ids_sub)
    counts, order, inv_order, info = build_csr(levels, G)

    # Concatenate slope matrices if any
    ns = sum(m -> size(m, 2), term.slopes; init = 0)
    n = length(rows)
    if ns > 0
        slopes_raw = Matrix{Float64}(undef, n, ns)
        c = 1
        for m in term.slopes
            sm = size(m, 2)
            slopes_raw[:, c:c+sm-1] = m[rows, :]
            c += sm
        end
        slopes_sorted = slopes_raw[order, :]
        # Standardize slopes for numerical stability (matching reghdfe5.mata)
        slope_stdevs = standardize_matrix!(slopes_sorted)
    else
        slopes_raw = zeros(Float64, n, 0)
        slopes_sorted = zeros(Float64, n, 0)
        slope_stdevs = Float64[]
    end

    slope_names = length(term.slope_names) == ns ? copy(term.slope_names) :
                  ["slope_$j" for j in 1:ns]
    varnames = [term.name]

    Factor(
        term.name,
        varnames,
        levels,
        G,
        counts,
        order,
        inv_order,
        info,
        term.has_intercept,
        slope_names,
        slopes_raw,
        slopes_sorted,
        slope_stdevs,
        false,
        Float64[],
        Float64[],
        zeros(Float64, G, ns),
        Matrix{Float64}[],
        zeros(Float64, 0, 0),
        zeros(Float64, 0, 0),
    )
end

function build_constant_factor(n::Int)::Factor
    levels = ones(Int32, n)
    counts = [n]
    order = collect(1:n)
    inv_order = collect(1:n)
    info = [1, n + 1]
    Factor(
        "_cons",
        ["_cons"],
        levels,
        1,
        counts,
        order,
        inv_order,
        info,
        true,
        String[],
        zeros(Float64, n, 0),
        zeros(Float64, n, 0),
        Float64[],
        false,
        Float64[],
        Float64[],
        zeros(Float64, 1, 0),
        Matrix{Float64}[],
        zeros(Float64, 0, 0),
        zeros(Float64, 0, 0),
    )
end

# Compute extended absvar names (for DoF table and savefe labels)
function compute_extended_absvars(factors::Vector{Factor})::Vector{String}
    ext = String[]
    for f in factors
        if f.has_intercept
            push!(ext, f.name)
        end
        for sn in f.slope_names
            push!(ext, "$(f.name)#c.$sn")
        end
    end
    return ext
end

# Drop singletons (and FE groups with sum(y*w) == 0 when check_fe_sep=true)
function find_usable_sample(y::AbstractVector{Float64},
                            terms::Vector{AbsorbTerm},
                            true_w::Union{Nothing, Vector{Float64}},
                            weight_type::Symbol;
                            drop_singletons::Bool = true,
                            check_fe_sep::Bool = true)::Tuple{Vector{Int}, Int, Int}
    n = length(y)
    if isempty(terms)
        return collect(1:n), 0, 0
    end
    # Pre-encode each term once for fast cascading
    encoded = [encode_interaction(t.ids) for t in terms]
    keep = trues(n)
    num_singletons = 0
    num_fe_sep = 0
    changed = true

    while changed
        changed = false
        for (t_idx, (levels, G)) in enumerate(encoded)
            term = terms[t_idx]
            has_slopes = !isempty(term.slopes)
            # Only drop singleton groups on terms with intercept (or fewer obs than 1+num_slopes)
            ns = sum(m -> size(m, 2), term.slopes; init = 0)
            min_needed = (term.has_intercept ? 1 : 0) + ns

            cnt = zeros(Int, G)
            fw_cnt = (weight_type == :fweight && true_w !== nothing) ? zeros(Float64, G) : nothing
            ysum = check_fe_sep ? zeros(Float64, G) : nothing

            @inbounds for i in 1:n
                if keep[i]
                    g = levels[i]
                    cnt[g] += 1
                    if fw_cnt !== nothing
                        fw_cnt[g] += true_w[i]
                    end
                    if ysum !== nothing
                        yi = y[i]
                        if true_w !== nothing
                            yi *= true_w[i]
                        end
                        ysum[g] += yi
                    end
                end
            end

            # Pass 1: singletons (matching reghdfe)
            if drop_singletons
                @inbounds for i in 1:n
                    if keep[i]
                        g = levels[i]
                        is_sing = if !has_slopes
                            fw_cnt !== nothing ? (fw_cnt[g] <= 1.0 && cnt[g] == 1) : (cnt[g] == 1)
                        else
                            # With slopes, drop only if group has only 1 obs (singleton)
                            # (Groups with <= min_needed obs are handled naturally by invsym)
                            cnt[g] == 1
                        end
                        if is_sing
                            keep[i] = false
                            num_singletons += 1
                            changed = true
                        end
                    end
                end
            end

            # Pass 2: FE separation (groups where y is always 0)
            if check_fe_sep && ysum !== nothing
                @inbounds for i in 1:n
                    if keep[i]
                        g = levels[i]
                        if ysum[g] == 0.0
                            keep[i] = false
                            num_fe_sep += 1
                            changed = true
                        end
                    end
                end
            end
        end
    end
    return findall(keep), num_singletons, num_fe_sep
end

# Construct HDFEObject from AbsorbTerms (including initial singleton/fe-sep cascade)
function init_hdfe(y::AbstractVector{Float64},
                   terms::Vector{AbsorbTerm};
                   true_w::Union{Nothing, Vector{Float64}} = nothing,
                   weight_type::Symbol = :none,
                   weight_var::String = "",
                   drop_singletons::Bool = true,
                   check_fe_sep::Bool = true,
                   transform::Symbol = :symmetric_kaczmarz,
                   acceleration::Symbol = :conjugate_gradient,
                   tolerance::Float64 = 1e-8,
                   maxiter::Int = 10_000,
                   accel_start::Int = 6,
                   accel_freq::Int = 3,
                   min_ok::Int = 1,
                   prune::Bool = false,
                   dofadjustments::Vector{Symbol} = [:clusters, :pairwise, :continuous],
                   verbose::Int = 0)::HDFEObject
    n_full = length(y)
    noabsorb = isempty(terms)

    if noabsorb
        rows = collect(1:n_full)
        factors = [build_constant_factor(n_full)]
        absvars = ["_cons"]
        ext = ["_cons"]
        save_fe = falses(1)
        num_sing = 0
        num_fesep = 0
    else
        rows, num_sing, num_fesep = find_usable_sample(
            y, terms, true_w, weight_type;
            drop_singletons = drop_singletons,
            check_fe_sep = check_fe_sep
        )
        isempty(rows) && error("Insufficient observations after dropping singleton/separated observations (rc=2001)")
        factors = [build_factor(t, rows) for t in terms]
        absvars = [t.name for t in terms]
        ext = compute_extended_absvars(factors)
        save_fe = BitVector([!isempty(t.save_target) for t in terms])
    end

    n = length(rows)
    G_ext = length(ext)
    h = HDFEObject(
        factors, absvars, ext, noabsorb,
        n_full, rows, drop_singletons, num_sing, num_fesep,
        false, weight_type, weight_var, ones(Float64, n),
        transform, acceleration, tolerance, maxiter,
        accel_start, accel_freq, min_ok, prune, nothing, 0, 0, 0,
        0, 0, -1.0, false, save_fe, verbose,
        copy(dofadjustments), Int[], Int[], BitVector(), BitVector(),
        0, 0, 0, 0, G_ext
    )
    if prune && length(factors) == 2 &&
       factors[1].has_intercept && factors[2].has_intercept &&
       isempty(factors[1].slope_names) && isempty(factors[2].slope_names)
        init_prune_1core!(h)
    end
    return h
end

# Reload HDFEObject on a subset of current sample indices (mirroring trim_separated_obs + HDFE.reload)
function reload_hdfe!(h::HDFEObject, keep_local_idx::Vector{Int},
                      weight_type::Symbol, weight_var::String,
                      true_w_sub::Union{Nothing, Vector{Float64}})::Vector{Int}
    # keep_local_idx are indices in 1..length(h.sample)
    if h.noabsorb
        h.sample = h.sample[keep_local_idx]
        n = length(keep_local_idx)
        h.factors = [build_constant_factor(n)]
        h.weight = ones(Float64, n)
        h.has_weights = false
        h.weight_type = weight_type
        h.weight_var = weight_var
        return keep_local_idx
    end

    # Cascade singletons on the trimmed subset
    n_prev = length(keep_local_idx)
    local_keep = trues(n_prev)
    new_sing = 0

    if h.drop_singletons
        # Re-encode current factors on keep_local_idx
        sub_levels = [encode_ids(f.levels[keep_local_idx]) for f in h.factors]
        changed = true
        while changed
            changed = false
            for (fi, (lvl, G)) in enumerate(sub_levels)
                cnt = zeros(Int, G)
                fw_cnt = (weight_type == :fweight && true_w_sub !== nothing) ? zeros(Float64, G) : nothing
                @inbounds for i in 1:n_prev
                    if local_keep[i]
                        g = lvl[i]
                        cnt[g] += 1
                        fw_cnt !== nothing && (fw_cnt[g] += true_w_sub[i])
                    end
                end
                @inbounds for i in 1:n_prev
                    if local_keep[i]
                        g = lvl[i]
                        is_sing = (fw_cnt !== nothing && isempty(h.factors[fi].slope_names)) ?
                                  (fw_cnt[g] <= 1.0 && cnt[g] == 1) : (cnt[g] == 1)
                        if is_sing
                            local_keep[i] = false
                            new_sing += 1
                            changed = true
                        end
                    end
                end
            end
        end
    end

    final_local = keep_local_idx[local_keep]
    isempty(final_local) && error("Insufficient observations after dropping separated observations (rc=2001)")
    h.num_singletons += new_sing
    h.sample = h.sample[final_local]

    # Rebuild each Factor on final_local
    new_factors = Vector{Factor}(undef, length(h.factors))
    for (fi, f) in enumerate(h.factors)
        lvl_new, G_new = encode_ids(f.levels[final_local])
        counts, order, inv_order, info = build_csr(lvl_new, G_new)
        ns = size(f.slopes_raw, 2)
        if ns > 0
            sraw = f.slopes_raw[final_local, :]
            ssort = sraw[order, :]
            sstd = standardize_matrix!(ssort)
        else
            sraw = zeros(Float64, length(final_local), 0)
            ssort = zeros(Float64, length(final_local), 0)
            sstd = Float64[]
        end
        new_factors[fi] = Factor(
            f.name, copy(f.varnames), lvl_new, G_new, counts, order, inv_order, info,
            f.has_intercept, copy(f.slope_names), sraw, ssort, sstd,
            false, Float64[], Float64[], zeros(Float64, G_new, ns),
            Matrix{Float64}[], zeros(Float64, 0, 0), zeros(Float64, 0, 0)
        )
    end
    h.factors = new_factors
    h.weight = ones(Float64, length(final_local))
    h.has_weights = false
    h.weight_type = weight_type
    h.weight_var = weight_var
    h.bg = nothing
    h.num_pruned = 0
    return final_local
end

# --------------------------------------------------------------------------
# Weight updates & slope Gram matrix precomputation (matching reghdfe5.mata)
# --------------------------------------------------------------------------
function update_cvar_objects!(f::Factor)
    ns = size(f.slopes_sorted, 2)
    ns == 0 && return nothing
    G = f.num_levels
    has_w = f.has_weights
    w = f.w_sorted
    Z = f.slopes_sorted

    if f.has_intercept
        f.slope_means = Matrix{Float64}(undef, G, ns)
        @inbounds for g in 1:G
            a = f.info[g]; b = f.info[g + 1] - 1
            if a > b
                f.slope_means[g, :] .= 0.0
                continue
            end
            denom = has_w ? f.weighted_counts[g] : Float64(b - a + 1)
            for s in 1:ns
                acc = 0.0
                if has_w
                    for p in a:b
                        acc += w[p] * Z[p, s]
                    end
                else
                    for p in a:b
                        acc += Z[p, s]
                    end
                end
                f.slope_means[g, s] = denom > 0.0 ? acc / denom : 0.0
            end
        end
    end

    f.inv_xx = Vector{Matrix{Float64}}(undef, G)
    @inbounds for g in 1:G
        a = f.info[g]; b = f.info[g + 1] - 1
        if a > b
            f.inv_xx[g] = zeros(Float64, ns, ns)
            continue
        end
        xx = zeros(Float64, ns, ns)
        if f.has_intercept
            for r in 1:ns
                mr = f.slope_means[g, r]
                for c in r:ns
                    mc = f.slope_means[g, c]
                    acc = 0.0
                    if has_w
                        for p in a:b
                            acc += w[p] * (Z[p, r] - mr) * (Z[p, c] - mc)
                        end
                    else
                        for p in a:b
                            acc += (Z[p, r] - mr) * (Z[p, c] - mc)
                        end
                    end
                    xx[r, c] = acc
                    xx[c, r] = acc
                end
            end
        else
            for r in 1:ns
                for c in r:ns
                    acc = 0.0
                    if has_w
                        for p in a:b
                            acc += w[p] * Z[p, r] * Z[p, c]
                        end
                    else
                        for p in a:b
                            acc += Z[p, r] * Z[p, c]
                        end
                    end
                    xx[r, c] = acc
                    xx[c, r] = acc
                end
            end
        end
        inv_g, _ = invsym_sweep(xx)
        f.inv_xx[g] = inv_g
    end
    return nothing
end

function load_weights!(h::HDFEObject, weight_type::Symbol, weight_var::String,
                       w::Union{Nothing, AbstractVector{Float64}})
    h.weight_type = weight_type
    h.weight_var = weight_var
    h.has_weights = (weight_type != :none && w !== nothing)
    n = length(h.sample)
    if !h.has_weights
        h.weight = ones(Float64, n)
        for f in h.factors
            f.has_weights = false
            f.w_sorted = Float64[]
            f.weighted_counts = Float64[]
            update_cvar_objects!(f)
        end
    else
        update_sorted_weights!(h, w)
    end
    return nothing
end

function update_sorted_weights!(h::HDFEObject, w::AbstractVector{Float64})
    n = length(h.sample)
    @assert length(w) == n
    h.weight = Vector{Float64}(w)
    h.has_weights = true
    for f in h.factors
        f.has_weights = true
        ws = Vector{Float64}(undef, n)
        ord = f.order
        @inbounds for p in 1:n
            ws[p] = w[ord[p]]
        end
        # Rescale weights so min positive weight >= 1 for non-fweight (matches reghdfe5.mata)
        if h.weight_type != :fweight && n > 0
            min_w = minimum(ws)
            if min_w < 1e-6
                min_w = 1e-6
            end
            if 0.0 < min_w < 1.0
                inv_mw = 1.0 / min_w
                @inbounds @simd for p in 1:n
                    ws[p] *= inv_mw
                end
            end
        end
        G = f.num_levels
        wc = Vector{Float64}(undef, G)
        @inbounds for g in 1:G
            a = f.info[g]; b = f.info[g + 1] - 1
            s = 0.0
            for p in a:b
                s += ws[p]
            end
            wc[g] = s
        end
        f.w_sorted = ws
        f.weighted_counts = wc
        update_cvar_objects!(f)
    end
    return nothing
end

# --------------------------------------------------------------------------
# Single-FE projection (in-place on a single column vector `v`)
# Writes `proj = P_f(v)` into `out` (or subtracts `v -= P_f(v)` via `sweep_fe!`)
# --------------------------------------------------------------------------
function project_one_fe!(out::AbstractVector{Float64},
                         v::AbstractVector{Float64},
                         f::Factor,
                         tmp_sorted::Vector{Float64},
                         tmp_means::Vector{Float64};
                         store_alphas::Bool = false)
    n = length(v)
    G = f.num_levels
    ord = f.order
    info = f.info
    has_w = f.has_weights
    w = f.w_sorted
    ns = size(f.slopes_sorted, 2)

    if ns == 0
        # Pure intercept FE
        @inbounds for g in 1:G
            a = info[g]; b = info[g + 1] - 1
            if a > b
                tmp_means[g] = 0.0
                continue
            end
            s = 0.0
            if has_w
                for p in a:b
                    s += w[p] * v[ord[p]]
                end
                denom = f.weighted_counts[g]
            else
                for p in a:b
                    s += v[ord[p]]
                end
                denom = Float64(b - a + 1)
            end
            tmp_means[g] = denom > 0.0 ? s / denom : 0.0
        end
        if store_alphas
            f.tmp_alphas = reshape(copy(tmp_means), G, 1)
        end
        @inbounds for i in 1:n
            out[i] = tmp_means[f.levels[i]]
        end
    else
        # Intercept + slopes OR slopes-only (mirrors panelsolve_invsym)
        Z = f.slopes_sorted
        has_int = f.has_intercept
        alphas = store_alphas ? zeros(Float64, G, (has_int ? 1 : 0) + ns) : zeros(Float64, 0, 0)
        xy = Vector{Float64}(undef, ns)
        beta = Vector{Float64}(undef, ns)
        @inbounds for g in 1:G
            a = info[g]; b = info[g + 1] - 1
            a > b && continue
            ym = 0.0
            if has_int
                s = 0.0
                if has_w
                    for p in a:b
                        s += w[p] * v[ord[p]]
                    end
                    denom = f.weighted_counts[g]
                else
                    for p in a:b
                        s += v[ord[p]]
                    end
                    denom = Float64(b - a + 1)
                end
                ym = denom > 0.0 ? s / denom : 0.0
                fill!(xy, 0.0)
                for p in a:b
                    yp = v[ord[p]] - ym
                    wp = has_w ? w[p] : 1.0
                    for r in 1:ns
                        xy[r] += wp * (Z[p, r] - f.slope_means[g, r]) * yp
                    end
                end
                mul!(beta, f.inv_xx[g], xy)
                if store_alphas
                    alphas[g, 1] = ym - sum(f.slope_means[g, r] * beta[r] for r in 1:ns)
                    for r in 1:ns
                        alphas[g, 1 + r] = beta[r]
                    end
                end
                for p in a:b
                    val = ym
                    for r in 1:ns
                        val += (Z[p, r] - f.slope_means[g, r]) * beta[r]
                    end
                    tmp_sorted[p] = val
                end
            else
                fill!(xy, 0.0)
                for p in a:b
                    yp = v[ord[p]]
                    wp = has_w ? w[p] : 1.0
                    for r in 1:ns
                        xy[r] += wp * Z[p, r] * yp
                    end
                end
                mul!(beta, f.inv_xx[g], xy)
                if store_alphas
                    for r in 1:ns
                        alphas[g, r] = beta[r]
                    end
                end
                for p in a:b
                    val = 0.0
                    for r in 1:ns
                        val += Z[p, r] * beta[r]
                    end
                    tmp_sorted[p] = val
                end
            end
        end
        if store_alphas
            f.tmp_alphas = alphas
        end
        @inbounds for p in 1:n
            out[ord[p]] = tmp_sorted[p]
        end
    end
    return out
end

# Subtract projection of one FE in place: v .-= P_f(v)
@inline function sweep_one_fe!(v::AbstractVector{Float64},
                               f::Factor,
                               proj_buf::Vector{Float64},
                               tmp_sorted::Vector{Float64},
                               tmp_means::Vector{Float64};
                               store_alphas::Bool = false)
    project_one_fe!(proj_buf, v, f, tmp_sorted, tmp_means; store_alphas = store_alphas)
    @inbounds @simd for i in eachindex(v)
        v[i] -= proj_buf[i]
    end
    return v
end

# --------------------------------------------------------------------------
# Transforms (compute residual R(y) = (I - T)y, or projection T(y) if get_proj=true)
# --------------------------------------------------------------------------
function apply_transform!(out::AbstractVector{Float64},
                          y::AbstractVector{Float64},
                          h::HDFEObject,
                          proj_buf::Vector{Float64},
                          tmp_sorted::Vector{Float64},
                          tmp_means::Vector{Vector{Float64}};
                          get_proj::Bool = false)
    G = length(h.factors)
    tr = h.transform
    if tr == :cimmino
        fill!(out, 0.0)
        for g in 1:G
            project_one_fe!(proj_buf, y, h.factors[g], tmp_sorted, tmp_means[g];
                            store_alphas = h.storing_alphas && h.save_fe[g])
            @inbounds @simd for i in eachindex(out)
                out[i] += proj_buf[i]
            end
        end
        invG = 1.0 / G
        if get_proj
            @inbounds @simd for i in eachindex(out)
                out[i] *= invG
            end
        else
            @inbounds @simd for i in eachindex(out)
                out[i] = y[i] - out[i] * invG
            end
        end
    elseif tr == :kaczmarz
        copyto!(out, y)
        for g in 1:G
            sweep_one_fe!(out, h.factors[g], proj_buf, tmp_sorted, tmp_means[g];
                          store_alphas = h.storing_alphas && h.save_fe[g])
        end
        if get_proj
            @inbounds @simd for i in eachindex(out)
                out[i] = y[i] - out[i]
            end
        end
    else
        # :symmetric_kaczmarz (default, SPD operator!)
        copyto!(out, y)
        for g in 1:G
            sweep_one_fe!(out, h.factors[g], proj_buf, tmp_sorted, tmp_means[g];
                          store_alphas = h.storing_alphas && h.save_fe[g])
        end
        for g in G-1:-1:1
            sweep_one_fe!(out, h.factors[g], proj_buf, tmp_sorted, tmp_means[g];
                          store_alphas = h.storing_alphas && h.save_fe[g])
        end
        if get_proj
            @inbounds @simd for i in eachindex(out)
                out[i] = y[i] - out[i]
            end
        end
    end
    return out
end

@inline function hdfe_wdot(a::AbstractVector{Float64}, b::AbstractVector{Float64},
                           h::HDFEObject)::Float64
    return h.has_weights ? quaddot_weighted(a, b, h.weight) : quaddot(a, b)
end

# Relative difference matching Mata's reldif(a, b) = abs(a - b) / (abs(b) + 1)
function weighted_mean_reldif(y_new::AbstractVector{Float64},
                              y_old::AbstractVector{Float64},
                              h::HDFEObject)::Float64
    n = length(y_new)
    if h.has_weights
        w = h.weight
        s = 0.0
        sw = 0.0
        @inbounds for i in 1:n
            rd = abs(y_new[i] - y_old[i]) / (abs(y_old[i]) + 1.0)
            s += w[i] * rd
            sw += w[i]
        end
        return sw > 0.0 ? s / sw : 0.0
    else
        s = 0.0
        @inbounds for i in 1:n
            s += abs(y_new[i] - y_old[i]) / (abs(y_old[i]) + 1.0)
        end
        return s / n
    end
end

# --------------------------------------------------------------------------
# Column-level HDFE solvers (CG, SD, Aitken, Hybrid, None)
# Returns (iters, accuracy, converged)
# --------------------------------------------------------------------------
function solve_column!(y::AbstractVector{Float64}, h::HDFEObject,
                       accel::Symbol = h.acceleration)::Tuple{Int, Float64, Bool}
    n = length(y)
    G = length(h.factors)
    proj_buf = Vector{Float64}(undef, n)
    tmp_sorted = Vector{Float64}(undef, n)
    tmp_means = [Vector{Float64}(undef, f.num_levels) for f in h.factors]

    # Fast shortcut for 1 FE (unless storing alphas)
    if G == 1 && !h.storing_alphas
        sweep_one_fe!(y, h.factors[1], proj_buf, tmp_sorted, tmp_means[1])
        return 1, 0.0, true
    end

    tol = h.tolerance
    maxit = h.maxiter
    min_ok = h.min_ok
    eps_thresh = 1e-15

    if accel == :none
        resid = Vector{Float64}(undef, n)
        ok = 0
        for iter in 1:maxit
            apply_transform!(resid, y, h, proj_buf, tmp_sorted, tmp_means; get_proj = false)
            err = weighted_mean_reldif(resid, y, h)
            copyto!(y, resid)
            if err <= tol
                ok += 1
                ok >= min_ok && return iter, err, true
            end
        end
        return maxit, Inf, false

    elseif accel == :steepest_descent
        proj = Vector{Float64}(undef, n)
        ok = 0
        for iter in 1:maxit
            apply_transform!(proj, y, h, proj_buf, tmp_sorted, tmp_means; get_proj = true)
            # Check convergence on y - proj vs y
            err = if h.has_weights
                w = h.weight; s = 0.0; sw = 0.0
                @inbounds for i in 1:n
                    s += w[i] * (abs(proj[i]) / (abs(y[i]) + 1.0))
                    sw += w[i]
                end
                sw > 0.0 ? s / sw : 0.0
            else
                s = 0.0
                @inbounds for i in 1:n
                    s += abs(proj[i]) / (abs(y[i]) + 1.0)
                end
                s / n
            end
            if err <= tol
                ok += 1
                if ok >= min_ok
                    @inbounds @simd for i in 1:n
                        y[i] -= proj[i]
                    end
                    return iter, err, true
                end
            end
            yp = hdfe_wdot(y, proj, h)
            pp = hdfe_wdot(proj, proj, h)
            t = safe_divide(yp, pp)
            @inbounds @simd for i in 1:n
                y[i] -= t * proj[i]
            end
            if h.storing_alphas
                for g in 1:G
                    if h.save_fe[g]
                        h.factors[g].alphas .+= t .* h.factors[g].tmp_alphas
                    end
                end
            end
        end
        return maxit, Inf, false

    elseif accel == :aitken
        resid = Vector{Float64}(undef, n)
        y_old = fill(NaN, n)
        ok = 0
        for iter in 1:maxit
            apply_transform!(resid, y, h, proj_buf, tmp_sorted, tmp_means; get_proj = false)
            if iter >= h.accel_start && mod(iter, h.accel_freq) == 0 && !isnan(y_old[1])
                num = 0.0; den = 0.0
                if h.has_weights
                    w = h.weight
                    @inbounds for i in 1:n
                        d1 = resid[i] - y[i]
                        d2 = resid[i] - 2.0 * y[i] + y_old[i]
                        num += w[i] * d1 * d2
                        den += w[i] * d2 * d2
                    end
                else
                    @inbounds for i in 1:n
                        d1 = resid[i] - y[i]
                        d2 = resid[i] - 2.0 * y[i] + y_old[i]
                        num += d1 * d2
                        den += d2 * d2
                    end
                end
                t = safe_divide(num, den)
                @inbounds @simd for i in 1:n
                    resid[i] -= t * (resid[i] - y[i])
                end
            end
            err = weighted_mean_reldif(resid, y, h)
            copyto!(y_old, y)
            copyto!(y, resid)
            if err <= tol
                ok += 1
                ok >= min_ok && return iter, err, true
            end
        end
        return maxit, Inf, false

    elseif accel == :hybrid
        # 6 unaccelerated iterations, then CG with sym_kaczmarz (matches accelerate_hybrid)
        resid = Vector{Float64}(undef, n)
        for iter in 1:6
            apply_transform!(resid, y, h, proj_buf, tmp_sorted, tmp_means; get_proj = false)
            err = weighted_mean_reldif(resid, y, h)
            copyto!(y, resid)
            err <= tol && return iter, err, true
        end
        it2, acc2, conv2 = solve_column!(y, h, :conjugate_gradient)
        return 6 + it2, acc2, conv2

    else
        # :conjugate_gradient with Hestenes-Stiefel stopping rule (matches accelerate_cg!)
        r = Vector{Float64}(undef, n)
        v = Vector{Float64}(undef, n)
        imp = hdfe_wdot(y, y, h)
        if imp == 0.0
            return 0, 0.0, true
        end
        apply_transform!(r, y, h, proj_buf, tmp_sorted, tmp_means; get_proj = true)
        ssr = hdfe_wdot(r, r, h)
        u = copy(r)
        ok = 0

        for iter in 1:maxit
            apply_transform!(v, u, h, proj_buf, tmp_sorted, tmp_means; get_proj = true)
            uv = hdfe_wdot(u, v, h)
            if uv <= 0.0 && ssr <= eps_thresh
                return iter, 0.0, true
            end
            alpha = safe_divide(ssr, uv)
            recent_ssr = alpha * ssr
            imp -= recent_ssr
            @inbounds @simd for i in 1:n
                y[i] -= alpha * u[i]
                r[i] -= alpha * v[i]
            end
            ssr_old = ssr
            ssr = hdfe_wdot(r, r, h)
            beta = safe_divide(ssr, ssr_old)
            @inbounds @simd for i in 1:n
                u[i] = r[i] + beta * u[i]
            end

            # Hestenes-Stiefel error estimate
            num = abs(recent_ssr) <= eps_thresh ? 0.0 : recent_ssr
            den = max(imp, eps(Float64))
            err = sqrt(max(0.0, num / den))
            if err <= tol
                ok += 1
                ok >= min_ok && return iter, err, true
            end
        end
        return maxit, Inf, false
    end
end

# --------------------------------------------------------------------------
# Main partial_out! API (supports standardization, zeroing collinear cols, multithreading)
# --------------------------------------------------------------------------
function partial_out!(h::HDFEObject, Y::AbstractMatrix{Float64};
                      standardize::Bool = false,
                      first_is_depvar::Bool = false,
                      flush::Bool = true)::Tuple{Vector{Float64}, BitVector}
    n, k = size(Y)
    if flush
        h.iteration_count = 0
        h.accuracy = -1.0
    end
    k == 0 && return Float64[], BitVector()

    # Check norms before partialling out
    kept2 = Vector{Float64}(undef, k)
    @inbounds for j in 1:k
        kept2[j] = quaddot(view(Y, :, j), view(Y, :, j))
    end

    stdevs = if standardize
        sds = standardize_matrix!(Y)
        kept2 ./= sds .^ 2
        sds
    else
        ones(Float64, k)
    end

    # Special fast path: constant-only (noabsorb)
    if h.noabsorb
        wvec = h.has_weights ? h.weight : nothing
        @inbounds for j in 1:k
            col = view(Y, :, j)
            m = wmean(col, wvec)
            for i in 1:n
                col[i] -= m
            end
        end
        h.iteration_count = 1
        h.accuracy = 0.0
    else
        iters = zeros(Int, k)
        accs = zeros(Float64, k)
        convs = trues(k)

        if h.transform == :kaczmarz && h.acceleration == :conjugate_gradient
            @warn "Convergence is unlikely with transform=:kaczmarz and acceleration=:conjugate_gradient"
        end

        if k == 1 || h.storing_alphas
            for j in 1:k
                iters[j], accs[j], convs[j] = solve_column!(view(Y, :, j), h)
            end
        else
            Threads.@threads for j in 1:k
                iters[j], accs[j], convs[j] = solve_column!(view(Y, :, j), h)
            end
        end
        h.iteration_count = max(h.iteration_count, maximum(iters))
        h.accuracy = max(h.accuracy, maximum(accs))
        if !all(convs) && h.verbose >= 0
            @warn "HDFE partial_out! did not converge within $(h.maxiter) iterations (tol=$(h.tolerance))"
        end
    end

    if standardize
        @inbounds for j in 1:k
            sd = stdevs[j]
            col = view(Y, :, j)
            for i in 1:n
                col[i] *= sd
            end
        end
    end

    # Detect columns completely explained by fixed effects (mirrors reghdfe5.mata lines 1245-1260)
    collinear_tol = min(1e-6, h.tolerance / 10.0)
    ok = trues(k)
    @inbounds for j in 1:k
        col = view(Y, :, j)
        post_norm = quaddot(col, col)
        ratio = kept2[j] > 0.0 ? (post_norm / (standardize ? stdevs[j]^2 * kept2[j] : kept2[j])) : 0.0
        if ratio <= collinear_tol && !(first_is_depvar && j == 1)
            ok[j] = false
            fill!(col, 0.0)
        end
    end

    return stdevs, ok
end

# --------------------------------------------------------------------------
# Connected components (bipartite graph between two categorical FEs)
# --------------------------------------------------------------------------
function bipartite_components(a::Vector{Int32}, Ga::Int,
                              b::Vector{Int32}, Gb::Int;
                              return_labels::Bool = false)
    parent = collect(1:(Ga + Gb))
    rank = zeros(Int8, Ga + Gb)

    function find_root(x::Int)::Int
        r = x
        @inbounds while parent[r] != r
            r = parent[r]
        end
        @inbounds while x != r
            nx = parent[x]
            parent[x] = r
            x = nx
        end
        return r
    end

    @inbounds for idx in eachindex(a)
        ra = find_root(Int(a[idx]))
        rb = find_root(Ga + Int(b[idx]))
        if ra != rb
            if rank[ra] < rank[rb]
                parent[ra] = rb
            elseif rank[ra] > rank[rb]
                parent[rb] = ra
            else
                parent[rb] = ra
                rank[ra] += Int8(1)
            end
        end
    end

    n_comp = 0
    @inbounds for i in 1:(Ga + Gb)
        if find_root(i) == i
            n_comp += 1
        end
    end
    !return_labels && return n_comp

    root_to_id = Dict{Int, Int32}()
    labels = Vector{Int32}(undef, length(a))
    @inbounds for idx in eachindex(a)
        r = find_root(Int(a[idx]))
        labels[idx] = get!(root_to_id, r) do
            Int32(length(root_to_id) + 1)
        end
    end
    return n_comp, labels
end

# Optional 1-core mobility metadata initialization for 2 intercept-only FEs.
# Note: computes connected components and initializes BipartiteGraph structures only
# (does not perform full iterative 1-core graph reduction).
function init_prune_1core!(h::HDFEObject)
    f1, f2 = h.factors[1], h.factors[2]
    n_comp, sg_id = bipartite_components(f1.levels, f1.num_levels, f2.levels, f2.num_levels; return_labels = true)
    n = length(h.sample)
    deg1 = copy(f1.counts)
    deg2 = copy(f2.counts)
    keep_obs = trues(n)
    drop_order = Int[]
    drop_fe = Int8[]
    drop_lvl = Int32[]
    # Track adjacency counts; 1-core metadata retained for diagnostics
    h.bg = BipartiteGraph(f1.num_levels, f2.num_levels, n_comp, sg_id,
                          false, keep_obs, drop_order, drop_fe, drop_lvl)
    h.prune_g1 = 1
    h.prune_g2 = 2
    h.num_pruned = 0
    return nothing
end

# Check if every level of `f` lies inside a single level of `cluster_levels`
function is_nested_within(f::Factor, cluster_levels::Vector{Int32})::Bool
    seen = zeros(Int32, f.num_levels)
    @inbounds for i in eachindex(f.levels)
        g = f.levels[i]
        c = cluster_levels[i]
        sg = seen[g]
        if sg == Int32(0)
            seen[g] = c
        elseif sg != c
            return false
        end
    end
    return true
end

# --------------------------------------------------------------------------
# Exact mirror of FixedEffects::estimate_dof()
# --------------------------------------------------------------------------
function estimate_dof!(h::HDFEObject,
                       cluster_cols::Vector{Vector{Int32}},
                       cluster_names::Vector{String})::Vector{DoFRow}
    if h.noabsorb
        h.G_extended = 1
        h.doflist_K = [1]
        h.doflist_M = [0]
        h.doflist_exact = trues(1)
        h.doflist_nested = falses(1)
        h.df_a_initial = 1
        h.df_a_redundant = 0
        h.df_a = 1
        h.df_a_nested = 0
        return [DoFRow("_cons", 1, 0, 1, true, false)]
    end

    G = length(h.factors)
    subGs = [(f.has_intercept ? 1 : 0) + size(f.slopes_raw, 2) for f in h.factors]
    G_ext = sum(subGs)
    offsets = cumsum(subGs) .- subGs .+ 1

    doflist_K = zeros(Int, G_ext)
    doflist_M = zeros(Int, G_ext)
    doflist_exact = falses(G_ext)
    doflist_nested = falses(G_ext)
    df_a_nested = 0

    for g in 1:G
        i = offsets[g]
        j = i + subGs[g] - 1
        doflist_K[i:j] .= h.factors[g].num_levels
    end

    idx = [g for g in 1:G if h.factors[g].has_intercept]

    # (1)-(3) Check cluster nesting for intercept FEs
    if !isempty(cluster_cols) && (:clusters in h.dofadjustments)
        # First exact name match
        remaining = Int[]
        for g in idx
            i = offsets[g]
            if h.factors[g].name in cluster_names
                doflist_M[i] = h.factors[g].num_levels
                df_a_nested += doflist_M[i]
                doflist_exact[i] = true
                doflist_nested[i] = true
            else
                push!(remaining, g)
            end
        end
        idx = remaining

        # Next structural nesting inside any cluster variable
        for cl in cluster_cols
            isempty(idx) && break
            remaining = Int[]
            for g in idx
                i = offsets[g]
                if is_nested_within(h.factors[g], cl)
                    doflist_M[i] = h.factors[g].num_levels
                    df_a_nested += doflist_M[i]
                    doflist_exact[i] = true
                    doflist_nested[i] = true
                else
                    push!(remaining, g)
                end
            end
            idx = remaining
        end
    end

    # (4) Every non-nested intercept but the first has >= 1 redundant coef
    #     If any FE is nested in cluster, the first non-nested intercept also has >= 1 redundant coef
    if length(idx) > 1 || (length(idx) >= 1 && df_a_nested > 0)
        i_start = df_a_nested > 0 ? 1 : 2
        for k in i_start:length(idx)
            doflist_M[offsets[idx[k]]] = 1
        end
    end

    # (5) Mobility groups (connected components)
    if !isempty(idx)
        doflist_exact[offsets[idx[1]]] = true
    end
    do_pair = (:pairwise in h.dofadjustments)
    do_first = (:firstpair in h.dofadjustments)
    if (do_pair || do_first) && length(idx) >= 2
        pair_count = 0
        for a in 1:(length(idx) - 1)
            for b in (a + 1):length(idx)
                g = idx[a]
                hh = idx[b]
                i = offsets[hh]
                m = bipartite_components(h.factors[g].levels, h.factors[g].num_levels,
                                         h.factors[hh].levels, h.factors[hh].num_levels)
                doflist_M[i] = max(doflist_M[i], m)
                if b == 2 && a == 1
                    doflist_exact[i] = true
                end
                pair_count += 1
                do_first && break
            end
            pair_count > 0 && do_first && break
        end
    end

    # (6) Continuous slopes: zero (w/o intercept) or constant (w/ intercept) within FE level
    if :continuous in h.dofadjustments
        for g in 1:G
            f = h.factors[g]
            ns = size(f.slopes_raw, 2)
            ns == 0 && continue
            i_start = offsets[g] + (f.has_intercept ? 1 : 0)
            Z = f.slopes_raw
            has_int = f.has_intercept
            tol_zero = 1e-6
            res = zeros(Int, ns)
            @inbounds for lvl in 1:f.num_levels
                a = f.info[lvl]; b = f.info[lvl + 1] - 1
                a > b && continue
                for s in 1:ns
                    lo = Inf; hi = -Inf
                    for p in a:b
                        val = Z[f.order[p], s]
                        val < lo && (lo = val)
                        val > hi && (hi = val)
                    end
                    if has_int
                        (hi - lo) <= tol_zero && (res[s] += 1)
                    else
                        (abs(lo) + abs(hi)) <= tol_zero && (res[s] += 1)
                    end
                end
            end
            for s in 1:ns
                doflist_M[i_start + s - 1] = res[s]
            end
        end
    end

    h.G_extended = G_ext
    h.doflist_K = doflist_K
    h.doflist_M = doflist_M
    h.doflist_exact = doflist_exact
    h.doflist_nested = doflist_nested
    h.df_a_initial = sum(doflist_K)
    h.df_a_redundant = sum(doflist_M)
    h.df_a = h.df_a_initial - h.df_a_redundant
    h.df_a_nested = df_a_nested

    rows = DoFRow[]
    for i in 1:G_ext
        push!(rows, DoFRow(
            h.extended_absvars[i],
            doflist_K[i],
            doflist_M[i],
            doflist_K[i] - doflist_M[i],
            doflist_exact[i],
            doflist_nested[i]
        ))
    end
    return rows
end

# --------------------------------------------------------------------------
# Fixed-effect recovery (exact mirror of FixedEffects::store_alphas)
# --------------------------------------------------------------------------
function store_alphas!(h::HDFEObject, d_vec::Vector{Float64};
                       save_all::Bool = false)::Dict{String, Matrix{Float64}}
    out = Dict{String, Matrix{Float64}}()
    h.noabsorb && return out

    old_save = copy(h.save_fe)
    old_tr = h.transform
    old_tol = h.tolerance
    if save_all
        h.save_fe .= true
    end
    if !any(h.save_fe)
        return out
    end

    for (g, f) in enumerate(h.factors)
        if h.save_fe[g]
            ncols = (f.has_intercept ? 1 : 0) + size(f.slopes_sorted, 2)
            f.alphas = zeros(Float64, f.num_levels, ncols)
            f.tmp_alphas = zeros(Float64, f.num_levels, ncols)
        end
    end

    d_work = copy(d_vec)
    h.storing_alphas = true
    h.transform = :kaczmarz
    # Use steepest descent + kaczmarz as in reghdfe5.mata
    solve_column!(d_work, h, :steepest_descent)
    h.storing_alphas = false
    h.transform = old_tr
    h.tolerance = old_tol

    n = length(d_vec)
    for (g, f) in enumerate(h.factors)
        if !h.save_fe[g]
            continue
        end
        ns = size(f.slopes_sorted, 2)
        a_mat = f.alphas
        if ns > 0
            offset_col = f.has_intercept ? 1 : 0
            for s in 1:ns
                a_mat[:, offset_col + s] ./= f.slope_stdevs[s]
            end
        end
        # Expand to observation level (N x ncols)
        expanded = Matrix{Float64}(undef, n, size(a_mat, 2))
        @inbounds for j in 1:size(a_mat, 2), i in 1:n
            expanded[i, j] = a_mat[f.levels[i], j]
        end
        out[f.name] = expanded
        # Free temporary buffers
        f.alphas = zeros(Float64, 0, 0)
        f.tmp_alphas = zeros(Float64, 0, 0)
    end
    h.save_fe = old_save
    return out
end

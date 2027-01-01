# Native linear High-Dimensional Fixed Effects estimator mirroring Stata's `reghdfe` (`reghdfe5.mata`)
# Reuses src/hdfe.jl (partialling out, DoF, store_alphas!) and src/vce.jl (multi-way clustering, fix_psd!).

"""
    reghdfe(y, X, absorb_terms; ...) -> RegHDFEResult

Fits a linear regression with arbitrary high-dimensional fixed effects (and optional
absorbed continuous slopes `i.fe#c.z`, `i.fe##c.z`), matching Stata's `reghdfe` (`reghdfe5.mata`)
including finite-sample variance adjustments:
- `:unadjusted` (OLS): `q = N / (N - df_a - df_m)`
- `:robust` (HC1): `q = N / (N - df_a - df_m)`
- `:cluster` (1-way or multi-way with CGM PSD fix):
  `q = ((N - 1) / (N - nested_adj - df_a - df_m)) * (G / (G - 1))`
  where `nested_adj = (df_a_nested > 0 ? 1 : 0)` and `df_r = min(N - df_a - df_m, G - 1)`.

Supports weights (`:none`, `:aweight`, `:pweight`, `:fweight`). When `weight_type == :pweight`
and `vce` is `:unadjusted` (default), `vcetype` is automatically upgraded to `:robust`,
matching `reghdfe5.mata`.

Note: `prune = true` initializes 1-core mobility metadata (`BipartiteGraph`) for two
intercept-only FEs rather than performing full graph reduction.
"""
function reghdfe(y_in::AbstractVector{<:Real},
                 X_in::AbstractMatrix{<:Real},
                 absorb_terms::Vector{AbsorbTerm} = AbsorbTerm[];
                 depvar::AbstractString = "y",
                 xvars::Union{Nothing, Vector{String}} = nothing,
                 weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
                 weight_type::Symbol = :none,
                 weight_var::AbstractString = "",
                 cluster = nothing,
                 cluster_names::Union{Nothing, Vector{String}} = nothing,
                 vce::Union{Nothing, Symbol} = nothing,
                 keepsingletons::Bool = false,
                 tolerance::Float64 = 1e-8,
                 maxiter::Int = 10_000,
                 transform::Symbol = :symmetric_kaczmarz,
                 acceleration::Symbol = :conjugate_gradient,
                 prune::Bool = false,
                 dofadjustments::Vector{Symbol} = [:clusters, :pairwise, :continuous],
                 d::Bool = false,
                 savefe::Bool = false,
                 verbose::Int = 0)::RegHDFEResult
    n_full = length(y_in)
    k_full = size(X_in, 2)
    @assert size(X_in, 1) == n_full "X must have $n_full rows"
    full_varnames = xvars === nothing ? ["x$j" for j in 1:k_full] : copy(xvars)
    @assert length(full_varnames) == k_full "xvars length must match size(X, 2)"

    # Normalize weights specification
    w_type = weight_type
    if weights === nothing
        w_type = :none
    elseif w_type == :none
        w_type = :pweight
    end
    w_type in (:none, :aweight, :pweight, :fweight) ||
        error("unsupported weight_type: :$w_type (use :none, :aweight, :pweight, or :fweight)")

    # Normalize cluster input: vector of cluster vectors
    cluster_raw = if cluster === nothing
        Vector[]
    elseif cluster isa AbstractVector && !isempty(cluster) &&
           (cluster[1] isa AbstractVector && !(cluster[1] isa AbstractString))
        Vector[collect(c) for c in cluster]
    else
        Vector[collect(cluster)]
    end
    for cv in cluster_raw
        @assert length(cv) == n_full "cluster vector length ($(length(cv))) must match y ($n_full)"
    end
    cl_names = cluster_names === nothing ? ["cl$i" for i in eachindex(cluster_raw)] : copy(cluster_names)
    @assert length(cl_names) == length(cluster_raw) "cluster_names length must match cluster count"

    # Determine vcetype (matches Stata reghdfe5.mata)
    vcetype = if !isempty(cluster_raw)
        :cluster
    elseif vce === nothing
        w_type == :pweight ? :robust : :unadjusted
    elseif vce in (:unadjusted, :ols)
        w_type == :pweight ? :robust : :unadjusted
    elseif vce in (:robust, :hc1)
        :robust
    elseif vce == :cluster
        error("vce = :cluster requires passing cluster = ...")
    else
        error("unsupported vce option: :$vce (use :unadjusted, :robust, or :cluster)")
    end

    # Filter non-positive / non-finite weights before HDFE singleton cascade
    y_all = Float64.(y_in)
    X_all = Matrix{Float64}(X_in)
    true_w_all = weights === nothing ? nothing : Float64.(weights)
    if true_w_all !== nothing
        @assert length(true_w_all) == n_full "weights length must match y"
        pos_mask = BitVector(isfinite(true_w_all[i]) && true_w_all[i] > 0.0 for i in 1:n_full)
        if !all(pos_mask)
            pos_idx = findall(pos_mask)
            isempty(pos_idx) && error("No observations with positive weights remain")
            y_sub = y_all[pos_idx]
            X_sub = k_full > 0 ? X_all[pos_idx, :] : zeros(Float64, length(pos_idx), 0)
            tw_sub = true_w_all[pos_idx]
            terms_sub = AbsorbTerm[
                AbsorbTerm(
                    [v[pos_idx] for v in t.ids],
                    t.name,
                    t.has_intercept,
                    [m[pos_idx, :] for m in t.slopes],
                    copy(t.slope_names),
                    t.save_target
                ) for t in absorb_terms
            ]
            h = init_hdfe(y_sub, terms_sub;
                          true_w = tw_sub,
                          weight_type = w_type,
                          weight_var = String(weight_var),
                          drop_singletons = !keepsingletons,
                          check_fe_sep = false,
                          transform = transform,
                          acceleration = acceleration,
                          tolerance = tolerance,
                          maxiter = maxiter,
                          prune = prune,
                          dofadjustments = dofadjustments,
                          verbose = verbose)
            h.n_full = n_full
            h.sample = pos_idx[h.sample]
            local_sample = nothing
        else
            h = init_hdfe(y_all, absorb_terms;
                          true_w = true_w_all,
                          weight_type = w_type,
                          weight_var = String(weight_var),
                          drop_singletons = !keepsingletons,
                          check_fe_sep = false,
                          transform = transform,
                          acceleration = acceleration,
                          tolerance = tolerance,
                          maxiter = maxiter,
                          prune = prune,
                          dofadjustments = dofadjustments,
                          verbose = verbose)
        end
    else
        h = init_hdfe(y_all, absorb_terms;
                      true_w = nothing,
                      weight_type = :none,
                      weight_var = "",
                      drop_singletons = !keepsingletons,
                      check_fe_sep = false,
                      transform = transform,
                      acceleration = acceleration,
                      tolerance = tolerance,
                      maxiter = maxiter,
                      prune = prune,
                      dofadjustments = dofadjustments,
                      verbose = verbose)
    end

    # Extract estimation sample arrays
    sample = h.sample
    n = length(sample)
    y_raw = y_all[sample]
    X_raw = k_full > 0 ? X_all[sample, :] : zeros(Float64, n, 0)
    true_w = true_w_all === nothing ? nothing : true_w_all[sample]

    # Weight normalization matching reghdfe5.mata lines 2566-2585
    if w_type == :none
        sumweights = Float64(n)
        N = Float64(n)
        w_vec = nothing
        tmp_N = N
    elseif w_type == :fweight
        sumweights = quadsum(true_w)
        N = sumweights
        w_vec = true_w
        tmp_N = sumweights
    else # :aweight or :pweight
        sumweights = quadsum(true_w)
        N = Float64(n)
        w_vec = true_w .* (N / sumweights)
        tmp_N = N
    end

    has_intercept = any(f.has_intercept for f in h.factors)

    # Total sum of squares (unstandardized, matching reghdfe5.mata)
    ybar_raw = has_intercept ? wmean(y_raw, w_vec) : 0.0
    tss = if has_intercept
        dy = y_raw .- ybar_raw
        w_vec === nothing ? quaddot(dy, dy) : quaddot_weighted(dy, dy, w_vec)
    else
        w_vec === nothing ? quaddot(y_raw, y_raw) : quaddot_weighted(y_raw, y_raw, w_vec)
    end

    # Standardize for numerical conditioning (exact mirror of reghdfe5.mata)
    y_work = copy(y_raw)
    stdev_y = standardize_vector!(y_work)
    X_work = k_full > 0 ? copy(X_raw) : zeros(Float64, n, 0)
    stdev_x = k_full > 0 ? standardize_matrix!(X_work) : Float64[]
    means_y = has_intercept ? wmean(y_work, w_vec) : 0.0
    means_x = (has_intercept && k_full > 0) ? wmean(X_work, w_vec) : Float64[]

    # Load weights into HDFEObject and partial out [y, X]
    load_weights!(h, w_type, String(weight_var), true_w)
    mat = k_full > 0 ? hcat(y_work, X_work) : reshape(y_work, n, 1)
    _, ok_all = partial_out!(h, mat; standardize = false, first_is_depvar = true, flush = true)

    ok_x = k_full > 0 ? ok_all[2:(k_full + 1)] : BitVector()
    active_idx = findall(ok_x)
    k_act = length(active_idx)
    y_t = mat[:, 1]
    X_t = k_act > 0 ? mat[:, 1 .+ active_idx] : zeros(Float64, n, 0)

    tss_within = w_vec === nothing ? quaddot(y_t, y_t) : quaddot_weighted(y_t, y_t, w_vec)

    # Encode cluster variables on estimation sample & compute absorbed DoF
    cl_codes = Vector{Int32}[]
    cl_G = Int[]
    for cr in cluster_raw
        cc, cG = encode_ids(cr[sample])
        push!(cl_codes, cc)
        push!(cl_G, cG)
    end
    dof_rows = estimate_dof!(h, cl_codes, cl_names)

    # Bread matrix & collinearity check via invsym_sweep (matches reghdfe_rmcoll)
    if k_act > 0
        xx = quadcross(X_t, w_vec, X_t)
        inv_xx, kept_local = reghdfe_rmcoll(xx)
        rnk = length(kept_local)
    else
        inv_xx = zeros(Float64, 0, 0)
        kept_local = Int[]
        rnk = 0
    end

    KK = h.df_a + rnk
    df_r = N - Float64(KK)

    # Solve OLS via pivoted QR on kept columns (matches reghdfe5.mata lines 2606-2613)
    b_act = zeros(Float64, k_act)
    if rnk > 0
        if w_vec === nothing
            b_act[kept_local] = qrsolve_pivoted(view(X_t, :, kept_local), y_t)
        else
            sqw = sqrt.(w_vec)
            b_act[kept_local] = qrsolve_pivoted(view(X_t, :, kept_local) .* sqw, y_t .* sqw)
        end
    end

    resid = k_act > 0 ? (y_t .- X_t * b_act) : copy(y_t)
    rss = w_vec === nothing ? quaddot(resid, resid) : quaddot_weighted(resid, resid, w_vec)

    # Extend b and inv_xx with _cons when an intercept is absorbed (or noabsorb)
    means_x_act = (has_intercept && k_act > 0) ? means_x[active_idx] : Float64[]
    if has_intercept
        b_cons = k_act > 0 ? (means_y - dot(means_x_act, b_act)) : means_y
        b_ext = vcat(b_act, b_cons)
        if k_act > 0
            side = -(inv_xx * means_x_act)
            corner = (1.0 / tmp_N) + dot(means_x_act, -side)
            D = Matrix{Float64}(undef, k_act + 1, k_act + 1)
            D[1:k_act, 1:k_act] = inv_xx
            D[1:k_act, k_act + 1] = side
            D[k_act + 1, 1:k_act] = side'
            D[k_act + 1, k_act + 1] = corner
        else
            D = fill(1.0 / tmp_N, 1, 1)
        end
        dim_ext = k_act + 1
    else
        b_ext = b_act
        D = inv_xx
        dim_ext = k_act
    end

    # Build regressor matrix for robust / cluster meat (matches reghdfe5.mata lines 2635-2650)
    just_X = if vcetype != :unadjusted && dim_ext > 0
        if has_intercept
            JX = Matrix{Float64}(undef, n, k_act + 1)
            @inbounds for j in 1:k_act
                mj = means_x_act[j]
                for i in 1:n
                    JX[i, j] = X_t[i, j] + mj
                end
            end
            @inbounds for i in 1:n
                JX[i, k_act + 1] = 1.0
            end
            JX
        else
            X_t
        end
    else
        zeros(Float64, 0, 0)
    end

    # Finite-sample linear VCE (vce_small in reghdfe5.mata lines 2658-2918)
    psd_fixed = false
    n_clust = nothing
    if dim_ext == 0
        V_ext = zeros(Float64, 0, 0)
    elseif vcetype == :unadjusted
        dof_adj = df_r > 0.0 ? (N / df_r) : NaN
        V_ext = (rss / N) * dof_adj .* D
    elseif vcetype == :robust
        w_r = if w_type == :none
            resid .^ 2
        elseif w_type == :fweight
            (resid .^ 2) .* w_vec
        else # :aweight or :pweight
            (resid .* w_vec) .^ 2
        end
        dof_adj = df_r > 0.0 ? (N / df_r) : NaN
        M = quadcross(just_X, w_r, just_X)
        V_ext = dof_adj .* (D * M * D)
    else # :cluster
        Q = length(cl_codes)
        score_mult = w_vec === nothing ? resid : (resid .* w_vec)
        scores = just_X .* score_mult
        M = zeros(Float64, dim_ext, dim_ext)
        for q in 1:Q
            sgn = isodd(q) ? 1.0 : -1.0
            for subset in combinations_idx(Q, q)
                if q == 1
                    idx = subset[1]
                    M .+= sgn .* cluster_meat(scores, cl_codes[idx], cl_G[idx])
                else
                    cols = [cl_codes[idx] for idx in subset]
                    jc, jG = encode_interaction(cols)
                    M .+= sgn .* cluster_meat(scores, jc, jG)
                end
            end
        end
        nc_min = minimum(cl_G)
        n_clust = nc_min
        nested_adj = h.df_a_nested > 0 ? 1.0 : 0.0
        denom_df = N - nested_adj - Float64(KK)
        dof_adj = (denom_df > 0.0 && nc_min > 1) ?
                  (((N - 1.0) / denom_df) * (Float64(nc_min) / Float64(nc_min - 1))) : NaN
        V_ext = dof_adj .* (D * M * D)
        if Q > 1
            psd_fixed = fix_psd!(V_ext; report_constant = has_intercept)
        end
        df_r = min(df_r, Float64(nc_min - 1))
    end

    # Symmetrize V
    @inbounds for j in 1:dim_ext, i in (j + 1):dim_ext
        v = 0.5 * (V_ext[i, j] + V_ext[j, i])
        V_ext[i, j] = v
        V_ext[j, i] = v
    end

    # Joint Wald F statistic on kept slopes (matches reghdfe5.mata lines 2692-2700)
    F_stat = NaN
    if rnk > 0 && all(isfinite, view(V_ext, kept_local, kept_local))
        Vk = V_ext[kept_local, kept_local]
        inv_Vk, kept_v = invsym_sweep(Vk)
        if length(kept_v) == rnk && all(kept_v)
            bk = b_ext[kept_local]
            F_val = dot(bk, inv_Vk * bk) / rnk
            F_stat = isfinite(F_val) ? max(F_val, 0.0) : NaN
        end
    end

    if any(!isfinite, V_ext)
        V_ext .= 0.0
    end

    # Undo standardization (matches reghdfe5.mata lines 2710-2726)
    rss *= stdev_y^2
    tss_within *= stdev_y^2
    resid .*= stdev_y
    if dim_ext > 0
        scale_x = has_intercept ? vcat(stdev_x[active_idx], 1.0) : stdev_x[active_idx]
        scale_x ./= stdev_y
        b_ext ./= scale_x
        V_ext ./= (scale_x * scale_x')
    end

    # Model statistics (matches reghdfe5.mata lines 2736-2745)
    used_df_r = N - Float64(KK) - Float64(h.df_a_nested)
    r2 = tss > 0.0 ? (1.0 - rss / tss) : NaN
    r2_a = (tss > 0.0 && used_df_r > 0.0) ?
           (1.0 - (rss / used_df_r) / (tss / (N - (has_intercept ? 1.0 : 0.0)))) : NaN
    r2_within = tss_within > 0.0 ? (1.0 - rss / tss_within) : NaN
    r2_a_within = (tss_within > 0.0 && used_df_r > 0.0) ?
                  (1.0 - (rss / used_df_r) / (tss_within / (used_df_r + rnk))) : NaN
    rmse = used_df_r == 0.0 ? sqrt(rss) : (used_df_r > 0.0 ? sqrt(rss / used_df_r) : NaN)
    ll = (N > 0.0 && rss > 0.0) ? (-0.5 * N * (1.0 + Base.log(2.0 * pi) + Base.log(rss / N))) : NaN
    ll_0 = (N > 0.0 && tss_within > 0.0) ? (-0.5 * N * (1.0 + Base.log(2.0 * pi) + Base.log(tss_within / N))) : NaN

    # Re-insert omitted variables as 0 into full vectors/matrices
    dim_full = has_intercept ? (k_full + 1) : k_full
    b_full = zeros(Float64, dim_full)
    V_full = zeros(Float64, dim_full, dim_full)
    omitted = falses(dim_full)
    kept_set = Set(active_idx[kept_local])
    for j in 1:k_full
        if !(j in kept_set)
            omitted[j] = true
        end
    end
    for (loc_i, glob_i) in enumerate(active_idx)
        b_full[glob_i] = b_ext[loc_i]
        for (loc_j, glob_j) in enumerate(active_idx)
            V_full[glob_i, glob_j] = V_ext[loc_i, loc_j]
        end
    end
    if has_intercept
        b_full[end] = b_ext[end]
        for (loc_i, glob_i) in enumerate(active_idx)
            V_full[glob_i, end] = V_ext[loc_i, end]
            V_full[end, glob_i] = V_ext[end, loc_i]
        end
        V_full[end, end] = V_ext[end, end]
    end
    se_full = [omitted[i] ? 0.0 : sqrt(max(V_full[i, i], 0.0)) for i in 1:dim_full]
    cons_val = has_intercept ? b_full[end] : 0.0
    se_cons_val = has_intercept ? se_full[end] : 0.0
    out_varnames = has_intercept ? vcat(full_varnames, "_cons") : copy(full_varnames)

    # Linear predictor xb and optional FE recovery (d / savefe)
    xb = k_full > 0 ? (X_raw * view(b_full, 1:k_full)) : zeros(Float64, n)
    if has_intercept
        xb .+= cons_val
    end
    d_vec = nothing
    fes_dict = nothing
    if d || savefe || any(h.save_fe)
        d_raw = y_raw .- xb .- resid
        if d
            d_vec = d_raw
        end
        if savefe || any(h.save_fe)
            fes_dict = store_alphas!(h, d_raw; save_all = savefe)
        end
    end

    conv = h.noabsorb || h.accuracy <= h.tolerance || h.iteration_count < h.maxiter
    return RegHDFEResult(
        out_varnames, b_full, se_full, V_full, omitted,
        cons_val, se_cons_val, has_intercept,
        String(depvar), N, n, n_full, h.num_singletons,
        rnk, rnk, df_r,
        r2, r2_a, r2_within, r2_a_within,
        rss, tss, tss_within, rmse, F_stat, ll, ll_0,
        vcetype, cl_names, length(cl_names), cl_G, n_clust, psd_fixed,
        copy(h.absvars), copy(h.extended_absvars), dof_rows,
        h.df_a, h.df_a_initial, h.df_a_redundant, h.df_a_nested, h.noabsorb,
        w_type, String(weight_var),
        h.iteration_count, conv, tolerance,
        sample, y_raw, X_raw,
        true_w === nothing ? [1.0] : true_w,
        resid, xb, d_vec, fes_dict, h
    )
end

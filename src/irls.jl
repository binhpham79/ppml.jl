# Core PPMLHDFE estimator (exact port of ppmlhdfe.mata)

# Fast (less accurate) least squares solver used when far from convergence.
# For large K (>= 32, e.g. saturated ETWFE-PPML grids), uses BLAS DGEMM for speed;
# final IRLS iterations and compute_vce always use full pivoted QR and Neumaier quadcross.
function fastsolve_ls(Zt::Vector{Float64}, Xt::Matrix{Float64}, w::Vector{Float64})::Vector{Float64}
    k = size(Xt, 2)
    k == 0 && return Float64[]
    if k >= 32
        sqw = sqrt.(w)
        Xw = Xt .* sqw
        zw = Zt .* sqw
        xx = Matrix{Float64}(undef, k, k)
        mul!(xx, Xw', Xw)
        xy = Vector{Float64}(undef, k)
        mul!(xy, Xw', zw)
        return qrsolve_pivoted(xx, xy)
    end
    xx = quadcross_sym(Xt, w)
    xy = quadcross_vec(Xt, w, Zt)
    return qrsolve_pivoted(xx, xy)
end

# Exact mirror of censor_mu(mu, y)
function censor_mu!(mu::Vector{Float64}, y::Vector{Float64})
    @inbounds for i in eachindex(mu)
        floor_i = max(5e-2 * y[i], 1e-3)
        if mu[i] < floor_i
            mu[i] = floor_i
        end
    end
    return mu
end

# Poisson deviance: 2 * sum(true_w * (mu - y + y*(log(y) - eta)))
function poisson_deviance(y::Vector{Float64}, eta::Vector{Float64}, mu::Vector{Float64},
                          true_w::Union{Nothing, Vector{Float64}})::Float64
    n = length(y)
    s = 0.0
    c = 0.0
    @inbounds for i in 1:n
        yi = y[i]
        term = mu[i] - yi
        if yi > 0.0
            term += yi * (log(yi) - eta[i])
        end
        if true_w !== nothing
            term *= true_w[i]
        end
        t = s + term
        c += abs(s) >= abs(term) ? (s - t) + term : (term - t) + s
        s = t
    end
    dev = s + c
    if 2.0 * dev / n < eps(Float64)
        return 0.0
    end
    dev = 2.0 * edittozerotol(dev, eps(Float64))
    return dev < 0.0 ? 0.0 : dev
end

# Log pseudolikelihood on original (unstandardized) scale
function poisson_ll(y_raw::Vector{Float64}, eta_raw::Vector{Float64}, mu_raw::Vector{Float64},
                    true_w::Union{Nothing, Vector{Float64}})::Float64
    n = length(y_raw)
    s = 0.0
    c = 0.0
    @inbounds for i in 1:n
        yi = y_raw[i]
        term = yi > 0.0 ? (yi * eta_raw[i] - mu_raw[i] - c_lgamma(yi + 1.0)) : -mu_raw[i]
        if true_w !== nothing
            term *= true_w[i]
        end
        t = s + term
        c += abs(s) >= abs(term) ? (s - t) + term : (term - t) + s
        s = t
    end
    return s + c
end

# Remove collinear columns from X after partialling out (matches remove_collinears)
function remove_collinears!(h::HDFEObject,
                            X::Matrix{Float64},
                            stdev_x::Vector{Float64},
                            not_basevar::BitVector,
                            full_varnames::Vector{String},
                            tol::Float64,
                            true_w::Union{Nothing, Vector{Float64}},
                            weight_type::Symbol,
                            weight_var::String,
                            verbose::Int)
    k = size(X, 2)
    k == 0 && return X, stdev_x, Int[]

    backup_tol = h.tolerance
    backup_wtype = h.weight_type
    backup_wvar = h.weight_var
    backup_w = copy(h.weight)
    backup_hasw = h.has_weights

    load_weights!(h, weight_type, weight_var, true_w)
    h.tolerance = tol

    data = copy(X)
    partial_out!(h, data; standardize = false, first_is_depvar = false, flush = true)

    h.tolerance = backup_tol
    if backup_hasw
        load_weights!(h, backup_wtype, backup_wvar, backup_w)
    else
        load_weights!(h, :none, "", nothing)
    end

    ok_vars = select_not_collinear(data, true_w)
    n_coll = k - length(ok_vars)
    n_coll == 0 && return X, stdev_x, Int[]

    coll_mask = trues(k)
    coll_mask[ok_vars] .= false
    coll_local = findall(coll_mask)
    active_global = findall(not_basevar)
    coll_global = active_global[coll_local]
    not_basevar[coll_global] .= false

    if verbose >= 0
        names = join(full_varnames[coll_global], " ")
        println("note: $n_coll variable$(n_coll > 1 ? "s" : "") omitted because of collinearity: $names")
    end

    return X[:, ok_vars], stdev_x[ok_vars], coll_global
end

# Inner IRLS loop mirroring GLM::inner_irls in ppmlhdfe.mata
function inner_irls!(h::HDFEObject,
                     y::Vector{Float64},
                     X::Matrix{Float64},
                     offset::Vector{Float64},
                     true_w::Union{Nothing, Vector{Float64}},
                     mu::Vector{Float64};
                     check_separation::Bool = false,
                     tolerance::Float64 = 1e-8,
                     target_inner_tol::Float64 = 1e-9,
                     maxiter::Int = 10_000,
                     mu_tol::Float64 = 1e-6,
                     use_exact_solver::Bool = false,
                     use_exact_partial::Bool = false,
                     use_heuristic_tol::Bool = true,
                     use_step_halving::Bool = false,
                     step_halving_memory::Float64 = 0.9,
                     max_step_halving::Int = 2,
                     min_ok::Int = 1,
                     stdev_y::Float64 = 1.0,
                     log_iters::Bool = false,
                     verbose::Int = 0)
    n, k = size(X)
    has_offset = !isempty(offset)
    censor_mu!(mu, y)

    highest_inner_tol = max(1e-12, min(target_inner_tol, 0.1 * tolerance))
    log_septol = log(mu_tol)
    eta = log.(mu)
    old_eta = copy(eta)
    zero_idx = findall(==(0.0), y)
    pos_idx = findall(>(0.0), y)

    sep_mask = falses(n)
    separated_obs = Int[]
    z = zeros(Float64, n)
    z_last = zeros(Float64, n)
    data = Matrix{Float64}(undef, n, k + 1)
    resid = zeros(Float64, n)
    b = zeros(Float64, k)

    dev = NaN
    eps_val = NaN
    ok = 0
    subiter = 0
    iter = 0
    iter_step_halving = false
    num_step_halving = 0
    eps_history = fill(NaN, 3)
    alt_tol = h.tolerance
    floor_mu = 100.0 * eps(Float64)
    edit_tol = min(tolerance, 1e-12)
    converged = false

    # Configure HDFE weight type to :aweight for IRLS working weights
    h.weight_type = :aweight
    h.weight_var = "<irls_mu>"

    while ok < min_ok && iter < maxiter
        iter += 1
        iter_fast_partial = !use_exact_partial && (iter > 1)
        iter_fast_solver = !iter_step_halving && !use_exact_solver && k > 0 && (h.tolerance > tolerance * 11.0)
        predicted_eps = NaN
        if use_heuristic_tol
            predicted_eps = predict_eps!(eps_history, isnan(eps_val) ? 1.0 : eps_val)
            if !isnan(predicted_eps)
                iter_fast_solver = iter_fast_solver && (predicted_eps > tolerance)
            end
        end

        # (a) Update IRLS weights: w = true_w * mu
        if any(!isfinite, mu)
            error("mu has non-finite values on iteration $iter; aborting (rc=9003)")
        end
        irls_w = true_w === nothing ? copy(mu) : (true_w .* mu)
        update_sorted_weights!(h, irls_w)

        # (b) Working depvar z = eta - offset - 1 + y/mu
        @inbounds for i in 1:n
            zi = eta[i] - 1.0 + (has_offset ? -offset[i] : 0.0)
            if !(check_separation && y[i] == 0.0)
                zi += y[i] / mu[i]
            end
            z[i] = zi
        end

        # (c) Data = (z, X) with warm-start on demeaned residuals
        if iter_fast_partial
            @inbounds @simd for i in 1:n
                data[i, 1] += z[i] - z_last[i]
            end
        else
            @inbounds for i in 1:n
                data[i, 1] = z[i]
            end
            if k > 0
                copyto!(view(data, :, 2:(k + 1)), X)
            end
        end

        # (d.1) Partial out fixed effects
        edittozerotol!(data, edit_tol)
        partial_out!(h, data; standardize = false, first_is_depvar = false, flush = true)
        edittozerotol!(data, edit_tol)
        subiter += h.iteration_count

        # (d.2) Solve beta and compute residuals
        zt = view(data, :, 1)
        Xt = view(data, :, 2:(k + 1))
        if k > 0
            if iter_fast_solver
                b = fastsolve_ls(Vector{Float64}(zt), Matrix{Float64}(Xt), irls_w)
            else
                sqw = sqrt.(irls_w)
                b = qrsolve_pivoted(Xt .* sqw, zt .* sqw)
            end
            copyto!(resid, zt)
            mul!(resid, Xt, b, -1.0, 1.0)
        else
            b = Float64[]
            copyto!(resid, zt)
        end

        # (e) Update eta = z - resid + offset
        if !iter_step_halving
            copyto!(old_eta, eta)
        end
        @inbounds @simd for i in 1:n
            eta[i] = z[i] - resid[i] + (has_offset ? offset[i] : 0.0)
        end

        # Optional mu-based separation detection
        if check_separation && !isempty(zero_idx)
            min_pos_eta = isempty(pos_idx) ? 0.0 : minimum(view(eta, pos_idx))
            adj_log_septol = log_septol + min(min_pos_eta + 5.0, 0.0)
            @inbounds for i in zero_idx
                if eta[i] <= adj_log_septol
                    sep_mask[i] = true
                end
            end
            separated_obs = findall(sep_mask)
        end

        # (f) Update mu = exp(eta)
        @inbounds @simd for i in 1:n
            e_clamped = clamp(eta[i], -700.0, 700.0)
            m = exp(e_clamped)
            mu[i] = m < floor_mu ? floor_mu : m
        end
        if !isempty(separated_obs)
            @inbounds for i in separated_obs
                mu[i] = 0.0
            end
        end

        # (g) Update deviance
        copyto!(z_last, z)
        old_dev = dev
        dev = poisson_deviance(y, eta, mu, true_w)
        delta_dev = old_dev - dev
        if isfinite(delta_dev) && dev < 0.1 * delta_dev
            delta_dev = dev
        end

        if iter > 1
            denom_eps = max(min(dev, old_dev), 0.1)
            eps_val = abs(delta_dev) / denom_eps

            if eps_val < tolerance
                inner_ok = if use_heuristic_tol && h.accuracy >= 0.0
                    h.accuracy <= 1.1 * highest_inner_tol || (length(h.factors) == 1 && isempty(h.factors[1].slope_names))
                else
                    h.tolerance <= 1.1 * highest_inner_tol || (length(h.factors) == 1 && isempty(h.factors[1].slope_names))
                end
                if !iter_fast_solver && inner_ok
                    ok += 1
                end
            elseif use_step_halving && delta_dev < 0.0 && num_step_halving < max_step_halving
                @inbounds @simd for i in 1:n
                    ei = step_halving_memory * old_eta[i] + (1.0 - step_halving_memory) * eta[i]
                    eta[i] = (num_step_halving > 0 && ei < -10.0) ? -10.0 : ei
                    mu[i] = max(exp(clamp(eta[i], -700.0, 700.0)), floor_mu)
                end
                iter_step_halving = true
                ok = 0
                num_step_halving += 1
            else
                iter_step_halving = false
                num_step_halving = 0
            end
        end

        if log_iters && verbose >= 0
            min_eta = minimum(eta)
            flags = string(iter_fast_partial ? ' ' : 'P',
                           iter_fast_solver  ? ' ' : 'S',
                           iter_step_halving ? 'H' : ' ',
                           ok > 0            ? 'O' : ' ')
            @printf("Iteration %3d:  deviance = %-11.5e  eps = %-9.4e  iters = %3d  tol = %5.0e  min(eta) = %6.2f  %s\n",
                    iter, dev * stdev_y, isnan(eps_val) ? NaN : eps_val, h.iteration_count, h.tolerance, min_eta, flags)
        end

        if iter_step_halving
            dev = old_dev
            continue
        end

        if ok >= min_ok || (ok >= 1 && dev == 0.0)
            converged = true
            break
        end

        # Adaptive inner tolerance schedule (exact mirror of ppmlhdfe.mata)
        if iter > 1 && eps_val < h.tolerance
            alt_tol = 10.0^(-ceil(log10(1.0 / max(0.1 * eps_val, eps(Float64)))))
            h.tolerance = max(min(0.1 * h.tolerance, alt_tol), highest_inner_tol)
        end
        if use_exact_partial && h.tolerance > tolerance
            h.tolerance = 0.1 * tolerance
        end
        if use_heuristic_tol && !isnan(predicted_eps) &&
           (predicted_eps <= tolerance <= eps_val) &&
           (1.1 <= h.tolerance / highest_inner_tol <= 10.1) &&
           (h.accuracy / highest_inner_tol <= 10.1)
            h.tolerance = 0.1 * h.tolerance
        end
    end

    return converged, dev, eps_val, iter, subiter, b, resid, data, z, eta, mu, separated_obs
end

"""
    ppmlhdfe(y, X, absorb_terms; ...)

Core matrix API matching Stata's `ppmlhdfe` v2.3.3.
- `y`: non-negative outcome vector (length N)
- `X`: N×K numeric design matrix (no constant; may have K=0)
- `absorb_terms`: vector of `AbsorbTerm` (empty vector for `noabsorb`)

Note: `prune = true` initializes 1-core mobility metadata (`BipartiteGraph`) for two
intercept-only FEs rather than performing full graph reduction.
"""
function ppmlhdfe(y_in::AbstractVector{<:Real},
                  X_in::AbstractMatrix{<:Real},
                  absorb_terms::Vector{AbsorbTerm} = AbsorbTerm[];
                  depvar::AbstractString = "y",
                  xvars::Union{Nothing, Vector{String}} = nothing,
                  offset::Union{Nothing, AbstractVector{<:Real}} = nothing,
                  exposure::Union{Nothing, AbstractVector{<:Real}} = nothing,
                  weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
                  weight_type::Symbol = :none,
                  weight_var::AbstractString = "",
                  cluster::Union{Nothing, AbstractVector, Vector{<:AbstractVector}} = nothing,
                  cluster_names::Vector{String} = String[],
                  separation::Vector{Symbol} = [:fe, :simplex, :relu],
                  keepsingletons::Bool = false,
                  guess::Symbol = :simple,
                  guess_var::Union{Nothing, AbstractVector{<:Real}} = nothing,
                  tolerance::Float64 = 1e-8,
                  itolerance::Float64 = -1.0,
                  maxiter::Int = 10_000,
                  standardize_data::Bool = true,
                  remove_collinear::Bool = true,
                  use_exact_solver::Bool = false,
                  use_exact_partial::Bool = false,
                  use_heuristic_tol::Bool = true,
                  use_step_halving::Bool = false,
                  step_halving_memory::Float64 = 0.9,
                  max_step_halving::Int = 2,
                  mu_tol::Float64 = 1e-6,
                  simplex_tol::Float64 = 1e-12,
                  simplex_maxiter::Int = 1000,
                  relu_tol::Float64 = 1e-4,
                  relu_zero_tol::Float64 = 1e-8,
                  relu_maxiter::Int = 100,
                  relu_strict::Bool = false,
                  relu_accelerate::Bool = false,
                  transform::Symbol = :symmetric_kaczmarz,
                  acceleration::Symbol = :conjugate_gradient,
                  prune::Bool = false,
                  dofadjustments::Vector{Symbol} = [:clusters, :pairwise, :continuous],
                  d::Bool = false,
                  savefe::Bool = false,
                  tagsep::Bool = false,
                  log::Bool = false,
                  verbose::Int = 0)::PPMLResult

    y_all = Float64.(y_in)
    X_all = Float64.(X_in)
    n_full, k_full = size(X_all)
    @assert length(y_all) == n_full "y and X must have the same number of rows"
    all(v -> v >= 0.0 && isfinite(v), y_all) || error("dependent variable must be finite and non-negative")

    if offset !== nothing && exposure !== nothing
        error("only one of offset or exposure can be specified")
    end
    offset_name = ""
    off_all = if exposure !== nothing
        all(v -> v > 0.0 && isfinite(v), exposure) || error("exposure must be strictly positive")
        offset_name = "ln(exposure)"
        Base.log.(Float64.(exposure))
    elseif offset !== nothing
        offset_name = "offset"
        Float64.(offset)
    else
        Float64[]
    end

    true_w_all = if weight_type != :none && weights !== nothing
        all(v -> v >= 0.0 && isfinite(v), weights) || error("weights must be non-negative and finite")
        Float64.(weights)
    else
        weight_type = :none
        nothing
    end

    # Normalize cluster input to Vector{Vector}
    cluster_raw = if cluster === nothing
        Vector[]
    elseif cluster isa Vector{<:AbstractVector}
        Vector[collect(c) for c in cluster]
    else
        Vector[collect(cluster)]
    end
    cl_names = isempty(cluster_names) ? ["cl_$j" for j in eachindex(cluster_raw)] : copy(cluster_names)

    # Normalize separation aliases (:ir => :relu)
    sep_list = [s == :ir ? :relu : s for s in separation]
    if tagsep
        sep_list = [:relu]
    end
    valid_sep = (:fe, :simplex, :relu, :mu)
    for s in sep_list
        s in valid_sep || error("invalid separation technique: $s")
    end

    full_varnames = xvars === nothing ? ["x$j" for j in 1:k_full] : copy(xvars)
    @assert length(full_varnames) == k_full "xvars length must match columns of X"

    target_inner_tol = itolerance > 0.0 ? itolerance : 1e-9
    start_inner_tol = 1e-4

    # 1. Initialize HDFE (singleton cascade + optional :fe separation)
    h = init_hdfe(
        y_all, absorb_terms;
        true_w = true_w_all,
        weight_type = weight_type,
        weight_var = String(weight_var),
        drop_singletons = !keepsingletons,
        check_fe_sep = (:fe in sep_list),
        transform = transform,
        acceleration = acceleration,
        tolerance = max(start_inner_tol, tolerance),
        maxiter = maxiter,
        prune = prune,
        dofadjustments = dofadjustments,
        verbose = verbose
    )

    sep_counts = Dict{Symbol, Int}(:fe => h.num_fe_separated, :simplex => 0, :relu => 0, :mu => 0)
    # Match Stata ppmlhdfe accounting: FE zero-sum groups dropped by HDFE [iw=y] are counted in
    # e(num_singletons); e(num_separated) counts simplex + relu + mu. (Detailed breakdown in separation_counts.)
    num_sep = 0

    # Subset data to current sample
    y = y_all[h.sample]
    X = k_full > 0 ? X_all[h.sample, :] : zeros(Float64, length(y), 0)
    off = isempty(off_all) ? Float64[] : off_all[h.sample]
    true_w = true_w_all === nothing ? nothing : true_w_all[h.sample]
    not_basevar = trues(k_full)

    # 2. Standardize y and X (matches GLM::init_variables)
    if standardize_data
        stdev_y = standardize_vector!(y)
        stdev_x = k_full > 0 ? standardize_matrix!(X) : Float64[]
    else
        stdev_y = 1.0
        stdev_x = ones(Float64, k_full)
    end

    # 3. Remove initial collinear variables
    if remove_collinear && size(X, 2) > 0
        X, stdev_x, _ = remove_collinears!(h, X, stdev_x, not_basevar, full_varnames,
                                           target_inner_tol, true_w, weight_type,
                                           String(weight_var), verbose)
    end

    # Helper to trim separated obs and update everything consistently
    function apply_trim!(keep_local::Vector{Int})
        tw_sub = true_w === nothing ? nothing : true_w[keep_local]
        final_local = reload_hdfe!(h, keep_local, weight_type, String(weight_var), tw_sub)
        y = y[final_local]
        X = size(X, 2) > 0 ? X[final_local, :] : zeros(Float64, length(y), 0)
        if !isempty(off)
            off = off[final_local]
        end
        if true_w !== nothing
            true_w = true_w[final_local]
        end
        if remove_collinear && size(X, 2) > 0
            X, stdev_x, _ = remove_collinears!(h, X, stdev_x, not_basevar, full_varnames,
                                               target_inner_tol, true_w, weight_type,
                                               String(weight_var), verbose)
        end
    end

    # 4. Separation checks (only if any y == 0)
    tagsep_vec = nothing
    zcert_vec = nothing
    if !all(>(0.0), y)
        if (:simplex in sep_list) && size(X, 2) > 0
            nd, keep_local = simplex_fix_separation!(
                h, y, X, true_w, weight_type, String(weight_var),
                target_inner_tol, simplex_tol, simplex_maxiter; verbose = verbose
            )
            if nd > 0
                sep_counts[:simplex] += nd
                num_sep += nd
                apply_trim!(keep_local)
            end
        end

        if (:relu in sep_list) && !all(>(0.0), y)
            nd, keep_local, is_sep, z_cert = relu_fix_separation!(
                h, y, X;
                tol = relu_tol,
                zero_tol = relu_zero_tol,
                maxiter = relu_maxiter,
                strict = relu_strict,
                accelerate = relu_accelerate,
                verbose = verbose,
                tagsep_mode = tagsep
            )
            if tagsep
                tagsep_full = falses(n_full)
                z_full = zeros(Float64, n_full)
                tagsep_full[h.sample] = is_sep
                z_full[h.sample] = z_cert
                tagsep_vec = tagsep_full
                zcert_vec = z_full
                # Return diagnostic result immediately
                return PPMLResult(
                    vcat(full_varnames, "_cons"), zeros(k_full + 1), zeros(k_full + 1),
                    zeros(k_full + 1, k_full + 1), falses(k_full + 1), 0.0, 0.0,
                    String(depvar), Float64(length(y)), length(y), n_full,
                    h.num_singletons, nd, 0, 0, 0.0, NaN, NaN, NaN, NaN, NaN,
                    isempty(cl_names) ? :robust : :cluster, cl_names, length(cl_names),
                    Int[], nothing, false, h.absvars, h.extended_absvars,
                    DoFRow[], 0, 0, 0, 0, h.noabsorb, weight_type, offset_name,
                    0, 0, true, tolerance, sep_list, sep_counts,
                    copy(h.sample), y_all[h.sample], X_all[h.sample, :], off,
                    true_w === nothing ? [1.0] : true_w, zeros(length(y)), zeros(length(y)),
                    nothing, nothing, h, tagsep_vec, zcert_vec
                )
            end
            if nd > 0
                sep_counts[:relu] += nd
                num_sep += nd
                apply_trim!(keep_local)
            end
        end
    elseif tagsep
        return PPMLResult(
            vcat(full_varnames, "_cons"), zeros(k_full + 1), zeros(k_full + 1),
            zeros(k_full + 1, k_full + 1), falses(k_full + 1), 0.0, 0.0,
            String(depvar), Float64(length(y)), length(y), n_full,
            h.num_singletons, 0, 0, 0, 0.0, NaN, NaN, NaN, NaN, NaN,
            isempty(cl_names) ? :robust : :cluster, cl_names, length(cl_names),
            Int[], nothing, false, h.absvars, h.extended_absvars,
            DoFRow[], 0, 0, 0, 0, h.noabsorb, weight_type, offset_name,
            0, 0, true, tolerance, sep_list, sep_counts,
            copy(h.sample), y_all[h.sample], X_all[h.sample, :], off,
            true_w === nothing ? [1.0] : true_w, zeros(length(y)), zeros(length(y)),
            nothing, nothing, h, falses(n_full), zeros(n_full)
        )
    end

    # 5. Initial guess for mu
    n = length(y)
    h.tolerance = max(start_inner_tol, tolerance)
    load_weights!(h, weight_type, String(weight_var), true_w)
    ybar_w = wmean(y, true_w)

    mu = if guess == :simple
        0.5 .* (y .+ ybar_w)
    elseif guess == :ols
        log_y_shift = Base.log.(y .+ ybar_w / 100.0)
        mat = hcat(log_y_shift, X)
        partial_out!(h, mat; standardize = false, first_is_depvar = true, flush = true)
        k_act = size(X, 2)
        if k_act > 0
            sqw = true_w === nothing ? ones(n) : sqrt.(true_w)
            b0 = qrsolve_pivoted(view(mat, :, 2:(k_act + 1)) .* sqw, view(mat, :, 1) .* sqw)
            r0 = mat[:, 1] .- view(mat, :, 2:(k_act + 1)) * b0
        else
            r0 = mat[:, 1]
        end
        exp.(clamp.(Base.log.(y .+ 1.0) .- r0, -700.0, 700.0))
    elseif guess == :variable
        guess_var === nothing && error("guess=:variable requires guess_var")
        mv = Float64.(guess_var[h.sample])
        all(isfinite, mv) || error("guess_var cannot contain missing/non-finite values")
        standardize_data && standardize_vector!(mv)
        mv
    else
        error("invalid guess method: $guess (must be :simple, :ols, or :variable)")
    end

    # 6. Main IRLS loop
    check_mu_sep = (:mu in sep_list)
    converged, dev, eps_val, iter, subiter, b_sol, resid, data, z_work, eta, mu, sep_mu =
        inner_irls!(
            h, y, X, off, true_w, mu;
            check_separation = check_mu_sep,
            tolerance = tolerance,
            target_inner_tol = target_inner_tol,
            maxiter = maxiter,
            mu_tol = mu_tol,
            use_exact_solver = use_exact_solver,
            use_exact_partial = use_exact_partial,
            use_heuristic_tol = use_heuristic_tol,
            use_step_halving = use_step_halving,
            step_halving_memory = step_halving_memory,
            max_step_halving = max_step_halving,
            stdev_y = stdev_y,
            log_iters = log,
            verbose = verbose
        )

    # Post-IRLS mu-separation trim & re-run
    if !isempty(sep_mu)
        sep_counts[:mu] += length(sep_mu)
        num_sep += length(sep_mu)
        verbose >= 0 && println("(IRLS step detected $(fmt_commas(length(sep_mu))) separated observation$(length(sep_mu) > 1 ? "s" : ""))")
        keep_mask = trues(length(y))
        keep_mask[sep_mu] .= false
        keep_local = findall(keep_mask)
        mu_prev = mu[keep_local]
        # Re-trim (matching trim_separated_obs)
        tw_sub = true_w === nothing ? nothing : true_w[keep_local]
        final_local = reload_hdfe!(h, keep_local, weight_type, String(weight_var), tw_sub)
        # Map mu_prev to final_local positions
        pos_map = Dict{Int, Int}(orig => pos for (pos, orig) in enumerate(keep_local))
        mu = [mu_prev[pos_map[orig]] for orig in final_local]
        y = y[final_local]
        X = size(X, 2) > 0 ? X[final_local, :] : zeros(Float64, length(y), 0)
        if !isempty(off)
            off = off[final_local]
        end
        if true_w !== nothing
            true_w = true_w[final_local]
        end
        if remove_collinear && size(X, 2) > 0
            X, stdev_x, _ = remove_collinears!(h, X, stdev_x, not_basevar, full_varnames,
                                               target_inner_tol, true_w, weight_type,
                                               String(weight_var), verbose)
        end
        h.tolerance = max(start_inner_tol, tolerance)
        load_weights!(h, weight_type, String(weight_var), true_w)
        backup_iter = iter
        backup_sub = subiter
        converged, dev, eps_val, iter2, subiter2, b_sol, resid, data, z_work, eta, mu, _ =
            inner_irls!(
                h, y, X, off, true_w, mu;
                check_separation = false,
                tolerance = tolerance,
                target_inner_tol = target_inner_tol,
                maxiter = maxiter,
                mu_tol = mu_tol,
                use_exact_solver = use_exact_solver,
                use_exact_partial = use_exact_partial,
                use_heuristic_tol = use_heuristic_tol,
                use_step_halving = use_step_halving,
                step_halving_memory = step_halving_memory,
                max_step_halving = max_step_halving,
                stdev_y = stdev_y,
                log_iters = log,
                verbose = verbose
            )
        iter = backup_iter + iter2
        subiter = backup_sub + subiter2
    end

    converged || @warn "PPMLHDFE did not converge in $iter iterations (eps=$eps_val)"

    # 7. Final DoF accounting
    n = length(y)
    k_act = size(X, 2)
    cl_codes = Vector{Int32}[]
    cl_G = Int[]
    for cr in cluster_raw
        cc, cG = encode_ids(cr[h.sample])
        push!(cl_codes, cc)
        push!(cl_G, cG)
    end
    dof_rows = estimate_dof!(h, cl_codes, cl_names)

    # 8. Pseudo log-likelihood on unstandardized scale
    y_raw = y_all[h.sample]
    eta_raw = eta .+ Base.log(stdev_y)
    mu_raw = mu .* stdev_y
    ll = poisson_ll(y_raw, eta_raw, mu_raw, true_w)
    ll0_mu = wmean(y_raw, true_w)
    ll0_eta = ll0_mu > 0.0 ? Base.log(ll0_mu) : 0.0
    ll_0 = poisson_ll(y_raw, fill(ll0_eta, n), fill(ll0_mu, n), true_w)
    r2_p = ll_0 != 0.0 ? (1.0 - ll / ll_0) : NaN
    dev_raw = dev * stdev_y

    # 9. Compute VCE (including _cons) on standardized scale, then rescale
    irls_w = true_w === nothing ? copy(mu) : (true_w .* mu)
    means_x = k_act > 0 ? wmean(X, irls_w) : Float64[]
    mean_eta = wmean(eta, irls_w) - (isempty(off) ? 0.0 : wmean(off, irls_w))
    Xt = k_act > 0 ? data[:, 2:(k_act + 1)] : zeros(Float64, n, 0)
    y_minus_mu = y .- mu

    b_ext, V_ext, kept_local, rnk, chi2, n_clust, df_resid, psd_fixed = compute_vce(
        Xt, means_x, irls_w, y_minus_mu, true_w, weight_type,
        b_sol, mean_eta, cl_codes, cl_G, h.df_a
    )

    # Track any additional collinearity dropped by invsym_sweep in final VCE
    active_global = findall(not_basevar)
    if k_act > 0 && length(kept_local) < k_act
        drop_mask = trues(k_act)
        drop_mask[kept_local] .= false
        not_basevar[active_global[findall(drop_mask)]] .= false
    end

    # 10. Save sum of fixed effects `d` and/or individual FEs (`savefe`)
    d_vec = nothing
    fes_dict = nothing
    if d || savefe || any(h.save_fe)
        # z = x*b + d + e; zz = xx*b + e => d = z - resid - x*b (centered w.r.t. irls_w)
        d_raw = z_work .- resid
        if k_act > 0
            d_raw .-= X * b_sol
        end
        d_raw .-= wmean(d_raw, irls_w)
        if d
            d_vec = d_raw
        end
        if savefe || any(h.save_fe)
            # Ensure weights are set to irls_w
            update_sorted_weights!(h, irls_w)
            fes_dict = store_alphas!(h, d_raw; save_all = savefe)
        end
    end

    # 11. Rescale coefficients & VCV back to original units
    b_ext[end] += Base.log(stdev_y)
    scale_x = vcat(stdev_x, 1.0)
    b_ext ./= scale_x
    V_ext ./= (scale_x * scale_x')

    # Re-insert omitted variables as 0 into full (K_full + 1) vectors/matrices
    b_full = zeros(Float64, k_full + 1)
    V_full = zeros(Float64, k_full + 1, k_full + 1)
    omitted = falses(k_full + 1)
    for j in 1:k_full
        if !not_basevar[j]
            omitted[j] = true
        end
    end
    idx_active = vcat(active_global, k_full + 1)
    # Only populate kept_local + _cons
    idx_kept_ext = vcat(kept_local, k_act + 1)
    idx_kept_full = vcat(active_global[kept_local], k_full + 1)
    b_full[idx_kept_full] = b_ext[idx_kept_ext]
    V_full[idx_kept_full, idx_kept_full] = V_ext[idx_kept_ext, idx_kept_ext]

    se_full = sqrt.(max.(diag(V_full), 0.0))
    n_obs_eff = (weight_type == :fweight && true_w !== nothing) ? quadsum(true_w) : Float64(n)

    # Restore true_w into HDFE state
    load_weights!(h, weight_type, String(weight_var), true_w)

    return PPMLResult(
        vcat(full_varnames, "_cons"),
        b_full, se_full, V_full, omitted,
        b_full[end], se_full[end],
        String(depvar), n_obs_eff, n, n_full,
        h.num_singletons + h.num_fe_separated, num_sep,
        rnk, rnk, df_resid,
        dev_raw, ll, ll_0, r2_p, chi2,
        isempty(cl_names) ? :robust : :cluster,
        cl_names, length(cl_names), cl_G, n_clust, psd_fixed,
        copy(h.absvars), copy(h.extended_absvars),
        dof_rows, h.df_a, h.df_a_initial, h.df_a_redundant, h.df_a_nested, h.noabsorb,
        weight_type, offset_name,
        iter, subiter, converged, tolerance, sep_list, sep_counts,
        copy(h.sample), y_raw, X_all[h.sample, :], off,
        true_w === nothing ? [1.0] : copy(true_w),
        eta_raw, mu_raw, d_vec, fes_dict, h,
        tagsep_vec, zcert_vec
    )
end

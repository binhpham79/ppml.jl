# Complete separation detection via Iterated Rectifier (ReLU / LSE weighting)
# Exact port of ppmlhdfe_separation_relu.mata & solve_lse in ppmlhdfe_functions.mata

# Weighted least-squares with equality constraints (y > 0) via method of weighting (Van Loan 1985)
function solve_lse!(h::HDFEObject,
                    u::Vector{Float64},
                    X::Matrix{Float64},
                    utilde::Vector{Float64},
                    xtilde::Matrix{Float64},
                    boundary_idx::Vector{Int},
                    interior_idx::Vector{Int},
                    accel_idx::Vector{Int},
                    accel_val::Float64)::Tuple{Vector{Float64}, Vector{Float64}, Float64, Int}
    n = length(u)
    k = size(X, 2)
    M = ceil(eps(Float64)^(-0.5)) # Van Loan rule of thumb (67108865.0)

    if k > 0
        norm_unc = isempty(boundary_idx) ? 1.0 : opnorm(view(X, boundary_idx, :), 1)
        norm_con = isempty(interior_idx) ? 1.0 : opnorm(view(X, interior_idx, :), 1)
        ratio = norm_con > 0.0 ? max(norm_unc / norm_con, 1.0) : 1.0
    else
        ratio = 1.0
    end
    yy = quaddot(u, u)
    epsilon_lse = max((yy / M) * ratio^2, 1e-8)

    w = fill(M, n)
    @inbounds for i in boundary_idx
        w[i] = 1.0
    end
    @inbounds for i in accel_idx
        w[i] = accel_val
    end

    load_weights!(h, :aweight, "<relu_lse>", w)
    # Reshape utilde into view of matrix for partial_out!
    u_mat = reshape(utilde, n, 1)
    partial_out!(h, u_mat; standardize = false, first_is_depvar = false, flush = true)
    ic = h.iteration_count
    if k > 0
        partial_out!(h, xtilde; standardize = false, first_is_depvar = false, flush = true)
        ic = max(ic, h.iteration_count)
        sqw = sqrt.(w)
        b = qrsolve_pivoted(xtilde .* sqw, utilde .* sqw)
        resid = utilde .- xtilde * b
    else
        b = Float64[]
        resid = copy(utilde)
    end
    return b, resid, epsilon_lse, ic
end

# Rescale certificate of separation z by mode of positive entries (matches prettify_z)
function prettify_z!(z::Vector{Float64})::Vector{Float64}
    zz = [round(Int64, 1e6 * v) for v in z if v > 0.0 && isfinite(v) && abs(v) < 1e12]
    isempty(zz) && return z
    counts = Dict{Int64, Int}()
    best_val = zz[1]; best_cnt = 0
    for v in zz
        c = get(counts, v, 0) + 1
        counts[v] = c
        if c > best_cnt
            best_cnt = c
            best_val = v
        end
    end
    best_val == 0 && return z
    rescale = 1e6 / Float64(best_val)
    if 0.01 <= rescale <= 100.0
        z .*= rescale
    end
    return z
end

"""
    relu_fix_separation!(h, y, X; tol=1e-4, zero_tol=1e-8, maxiter=100,
                         strict=false, accelerate=false, verbose=0)

Runs the Iterated Rectifier (ReLU) separation algorithm.
Returns `(num_sep, keep_local_idx, is_separated, z_cert)`.
"""
function relu_fix_separation!(h::HDFEObject,
                              y::Vector{Float64},
                              X::Matrix{Float64};
                              tol::Float64 = 1e-4,
                              zero_tol::Float64 = 1e-8,
                              maxiter::Int = 100,
                              strict::Bool = false,
                              accelerate::Bool = false,
                              verbose::Int = 0,
                              tagsep_mode::Bool = false)::Tuple{Int, Vector{Int}, BitVector, Vector{Float64}}
    n, k = size(X)
    is_boundary = (y .== 0.0)
    boundary_idx = findall(is_boundary)
    interior_idx = findall(.!is_boundary)
    n_bnd = length(boundary_idx)
    if n_bnd == 0
        return 0, collect(1:n), falses(n), zeros(Float64, n)
    end

    regtol = max(tol^2, 1e-13)
    backup_tol = h.tolerance
    backup_wtype = h.weight_type
    backup_wvar = h.weight_var
    backup_w = copy(h.weight)
    backup_hasw = h.has_weights
    backup_verbose = h.verbose

    h.tolerance = regtol
    h.verbose = verbose - 1

    u = Float64.(is_boundary)
    utilde = copy(u)
    xtilde = copy(X)
    u_last = copy(u)
    xbd = fill(NaN, n)
    xbd_prev1 = fill(NaN, n)
    xbd_prev2 = fill(NaN, n)
    accel_idx = Int[]
    accel_val = 1.0
    stuck = false

    ee_boundary = quaddot(u, u)
    ee_cum = 0.0
    prog1 = 0.0; prog2 = 0.0
    nc1 = -1; nc2 = -1
    num_sep = 0
    total_ic = 0
    iters_done = 0

    show_log = tagsep_mode || verbose > 0
    if show_log
        println("\nStarting ReLU (IR) separation test on $(fmt_commas(n_bnd)) suspect observations.")
    end

    for iter in 1:maxiter
        iters_done = iter
        xbd_prev2, xbd_prev1, xbd = xbd_prev1, xbd, xbd_prev2

        if iter == 1
            copyto!(utilde, u)
            copyto!(xtilde, X)
        else
            @inbounds @simd for i in 1:n
                utilde[i] += u[i] - u_last[i]
            end
        end
        copyto!(u_last, u)

        _, resid, eps_lse, ic = solve_lse!(h, u, X, utilde, xtilde,
                                           boundary_idx, interior_idx,
                                           accel_idx, accel_val)
        total_ic += ic
        delta = eps_lse + tol
        xbd = u .- resid

        ee = quaddot(resid, resid)
        ee_cum = (iter == 1) ? 0.0 : ee_cum + ee
        prog = ee_boundary > 0.0 ? 100.0 * ee_cum / ee_boundary : 100.0
        n_cand = count(i -> xbd[i] > delta, boundary_idx)

        if accelerate && !stuck && iter > 3 && (prog - prog2 < 1.0) && (n_cand == nc2)
            stuck = true
        end
        if stuck
            accel_idx = Int[]
            @inbounds for i in boundary_idx
                if !isnan(xbd_prev2[i]) && !isnan(xbd_prev1[i]) &&
                   (xbd_prev2[i] < 1.01 * xbd_prev1[i]) &&
                   (xbd_prev1[i] < 1.01 * xbd[i]) &&
                   (xbd[i] < -0.1 * delta)
                    push!(accel_idx, i)
                end
            end
            accel_val = isempty(accel_idx) ? 1.0 : min(256.0, 4.0 * accel_val)
        end

        if show_log
            @printf("  iter %3d | u'u = %10.4f | e'e = %10.4f | LB%% = %5.1f | min(e) = %9.5f | delta = %.3e | cands = %d\n",
                    iter, quaddot(u, u), ee, prog, minimum(resid), delta, n_cand)
        end

        prog2, prog1 = prog1, prog
        nc2, nc1 = nc1, n_cand

        # Zero out interior obs (y > 0)
        @inbounds for i in interior_idx
            xbd[i] = 0.0
        end
        # Zero out boundary obs within [-0.1*delta, delta]
        @inbounds for i in boundary_idx
            if -0.1 * delta <= xbd[i] <= delta
                xbd[i] = 0.0
            end
        end

        # Stopping rule 1: no negative predicted values on boundary
        if all(i -> xbd[i] >= 0.0, boundary_idx)
            num_sep = count(i -> xbd[i] > 0.0, boundary_idx)
            break
        end

        # Stopping rule 2: no negative residuals on boundary
        edittozerotol!(resid, zero_tol)
        if minimum(resid[boundary_idx]) >= 0.0
            @inbounds for i in boundary_idx
                if resid[i] > delta
                    xbd[i] = 0.0
                end
            end
            num_sep = count(i -> xbd[i] > 0.0, boundary_idx)
            break
        end

        if iter == maxiter
            h.tolerance = backup_tol
            h.verbose = backup_verbose
            if backup_hasw
                load_weights!(h, backup_wtype, backup_wvar, backup_w)
            else
                load_weights!(h, :none, "", nothing)
            end
            if strict
                error("separation via ReLU algorithm: maximum number of iterations ($maxiter) reached")
            else
                @warn "ReLU separation check: maximum number of iterations ($maxiter) reached; aborting"
                return 0, collect(1:n), falses(n), zeros(Float64, n)
            end
        end

        # Apply ReLU rectification on boundary observations
        @inbounds for i in boundary_idx
            u[i] = max(xbd[i], 0.0)
        end
    end

    # Restore HDFE state
    h.tolerance = backup_tol
    h.verbose = backup_verbose
    if backup_hasw
        load_weights!(h, backup_wtype, backup_wvar, backup_w)
    else
        load_weights!(h, :none, "", nothing)
    end

    if num_sep == 0
        return 0, collect(1:n), falses(n), zeros(Float64, n)
    end

    is_sep = falses(n)
    @inbounds for i in boundary_idx
        if xbd[i] > 0.0
            is_sep[i] = true
        end
    end
    keep_idx = findall(.!is_sep)
    verbose >= 0 && println("(ReLU method dropped $(fmt_commas(num_sep)) separated observation$(num_sep > 1 ? "s" : "") in $iters_done iterations)")
    z_cert = prettify_z!(copy(xbd))
    return num_sep, keep_idx, is_sep, z_cert
end

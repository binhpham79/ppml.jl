# Complete separation detection via modified Simplex method
# Exact port of ppmlhdfe_separation_simplex.mata (Correia, Guimarães, Zylkin 2019b)

# Presolve: remove the k free variables (betas) from the linear system (Luenberger Ch. 2)
function simplex_presolve(X_in::Matrix{Float64}; verbose::Int = 0)
    X = copy(X_in)
    n, k = size(X)
    A = zeros(Float64, n, k)
    nonbasic_vars = zeros(Int, k)
    keep_mask = trues(n)
    is_dropped = falses(k)
    tol = 100.0 * eps(Float64)

    for j in 1:k
        i = 0
        @inbounds for r in 1:n
            if X[r, j] != 0.0
                i = r
                break
            end
        end
        if i == 0
            X[:, j] .= 0.0
            is_dropped[j] = true
            continue
        end
        nonbasic_vars[j] = i
        keep_mask[i] = false

        piv = -1.0 / X[i, j]
        piv_row = piv .* X[i, :]
        piv_col = X[:, j]

        A[i, j] = 1.0
        ai = copy(A[i, :])
        @inbounds for c in 1:k, r in 1:n
            A[r, c] += piv_col[r] * piv * ai[c]
            X[r, c] += piv_col[r] * piv_row[c]
        end
        edittozerotol!(A, tol)
        edittozerotol!(X, tol)
    end

    X_out = any(keep_mask) ? A[keep_mask, :] : zeros(Float64, 0, k)
    if any(is_dropped)
        keep_cols = .!is_dropped
        nonbasic_vars = nonbasic_vars[keep_cols]
        X_out = X_out[:, keep_cols]
        k = count(keep_cols)
    end

    is_basic = trues(n)
    for nb in nonbasic_vars
        is_basic[nb] = false
    end
    basic_vars = findall(is_basic)
    return X_out, basic_vars, nonbasic_vars, keep_mask, k
end

# Run modified Simplex on suspect residual matrix X (boundary obs y==0)
# Returns (rc, keep_mask) where rc=0 on success, 430 if maxiter reached.
function simplex_flag_separated_obs(X_in::Matrix{Float64};
                                    maxiter::Int = 1000,
                                    verbose::Int = 0,
                                    rng::AbstractRNG = Random.MersenneTwister(12345))::Tuple{Int, BitVector}
    n = size(X_in, 1)
    if n == 0
        return 0, trues(0)
    end

    # Drop empty columns
    col_abs = vec(sum(abs, X_in; dims = 1))
    nonempty = findall(>(0.0), col_abs)
    if isempty(nonempty)
        return 0, trues(n)
    end
    X0 = X_in[:, nonempty]

    if verbose > 0 && any(x -> 0.0 < abs(x) < 1e-12, X0)
        @warn "simplex warning: input has very low non-zero values; might create numerical problems"
    end

    X, basic_vars, nonbasic_vars, keep_mask, k = simplex_presolve(X0; verbose = verbose)
    if n == k
        return 0, falses(n)
    end
    nb = n - k
    c_basic = ones(Float64, nb)
    c_nonbasic = ones(Float64, k)
    last_pivot_row = 0
    tol_r = 100.0 * eps(Float64)
    tol_x = 10.0 * eps(Float64)

    for iter in 1:maxiter
        # Relative costs r = c_nonbasic - c_basic' * X
        r = c_nonbasic .- vec(c_basic' * X)
        edittozerotol!(r, tol_r)

        max_val = maximum(r)
        if max_val <= 0.0
            costs = zeros(Float64, n)
            basic_idx = findall(keep_mask)
            costs[basic_idx] = c_basic
            costs[nonbasic_vars] = c_nonbasic
            return 0, BitVector(costs .> 0.5)
        end

        # Choose entering variable (break ties randomly to avoid cycling)
        cands = findall(==(max_val), r)
        pivot_col_pos = length(cands) == 1 ? cands[1] : cands[rand(rng, 1:length(cands))]
        entering_var = nonbasic_vars[pivot_col_pos]

        pivot_col = X[:, pivot_col_pos]
        if isempty(pivot_col) || all(<=(0.0), pivot_col)
            # Unbounded: zero cost of entering var and basic vars with negative col entry
            c_nonbasic[pivot_col_pos] = 0.0
            @inbounds for row in 1:nb
                if pivot_col[row] < 0.0
                    c_basic[row] = 0.0
                end
            end
            continue
        end

        # Choose leaving variable (row with highest positive entry, matching Stata)
        max_p = maximum(pivot_col)
        rcands = findall(==(max_p), pivot_col)
        if length(rcands) > 1
            shuffle!(rng, rcands)
        end
        pivot_row_pos = rcands[1]
        if pivot_row_pos == last_pivot_row && length(rcands) > 1
            pivot_row_pos = rcands[2]
        end
        leaving_var = basic_vars[pivot_row_pos]
        pivot = X[pivot_row_pos, pivot_col_pos]
        inv_piv = 1.0 / pivot

        # Apply Gauss-Jordan tableau pivot
        scaled_row = X[pivot_row_pos, :] .* inv_piv
        @inbounds for c in 1:k, row in 1:nb
            X[row, c] -= pivot_col[row] * scaled_row[c]
        end
        X[pivot_row_pos, :] = scaled_row
        @inbounds for row in 1:nb
            X[row, pivot_col_pos] = -pivot_col[row] * inv_piv
        end
        X[pivot_row_pos, pivot_col_pos] = inv_piv

        # Update basis
        keep_mask[entering_var] = true
        keep_mask[leaving_var] = false
        nonbasic_vars[pivot_col_pos] = leaving_var
        basic_vars[pivot_row_pos] = entering_var
        c_nonbasic[pivot_col_pos], c_basic[pivot_row_pos] = c_basic[pivot_row_pos], c_nonbasic[pivot_col_pos]

        edittozerotol!(X, tol_x)
        last_pivot_row = pivot_row_pos
    end

    return 430, trues(n)
end

"""
    simplex_fix_separation!(hdfe, y, X, true_w, weight_type, weight_var,
                            tol, simplex_tol, simplex_maxiter; verbose=0)

Detects separated observations using the Simplex method on collinear regressor
residuals evaluated at `y == 0`. Returns `(num_drop, kept_local_idx)`.
"""
function simplex_fix_separation!(h::HDFEObject,
                                 y::Vector{Float64},
                                 X::Matrix{Float64},
                                 true_w::Union{Nothing, Vector{Float64}},
                                 weight_type::Symbol,
                                 weight_var::String,
                                 tol::Float64,
                                 simplex_tol::Float64,
                                 simplex_maxiter::Int;
                                 verbose::Int = 0)::Tuple{Int, Vector{Int}}
    n, k = size(X)
    k == 0 && return 0, collect(1:n)
    all(>(0.0), y) && return 0, collect(1:n)

    pos_mask = y .> 0.0
    w_pos = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        if pos_mask[i]
            w_pos[i] = (weight_type == :fweight && true_w !== nothing) ? true_w[i] : 1.0
        else
            w_pos[i] = 0.0
        end
    end

    # Restrict sample to y > 0 via zero weights on y == 0
    backup_tol = h.tolerance
    backup_wtype = h.weight_type
    backup_wvar = h.weight_var
    backup_w = copy(h.weight)
    backup_hasw = h.has_weights

    load_weights!(h, :fweight, "<simplex_mask>", w_pos)
    h.tolerance = tol

    data = copy(X)
    partial_out!(h, data; standardize = false, first_is_depvar = false, flush = true)
    h.tolerance = backup_tol

    # Restore weights cleanly afterward if no separation found
    function restore_weights!()
        if backup_hasw
            load_weights!(h, backup_wtype, backup_wvar, backup_w)
        else
            load_weights!(h, :none, "", nothing)
        end
    end

    ok_vars = select_not_collinear(data, w_pos)
    if length(ok_vars) == k
        restore_weights!()
        return 0, collect(1:n)
    end

    flagged_mask = trues(k)
    flagged_mask[ok_vars] .= false
    flagged_vars = findall(flagged_mask)
    flagged_sample = findall(.!pos_mask)

    # Compute residuals of flagged regressors on y == 0 sample
    if length(flagged_vars) == k
        resid_mat = data[flagged_sample, :]
    else
        ok_data = data[:, ok_vars]
        fl_data = data[:, flagged_vars]
        sqw = sqrt.(w_pos)
        b = qrsolve_pivoted(ok_data .* sqw, fl_data .* sqw)
        resid_mat = fl_data[flagged_sample, :] .- ok_data[flagged_sample, :] * b
        edittozerotol!(resid_mat, 100.0 * eps(Float64))
    end

    # ok_obs_state: 0 = drop (sep), 1 = y==0 keep, 2 = y>0 keep
    ok_obs_state = Int8.(pos_mask) .+ Int8(1)
    ok_var_mask = trues(k)
    n_fl = length(flagged_sample)
    tmp_mask = falses(n_fl)

    # Test 1: inspect each residual column for constant sign
    lo = vec(minimum(resid_mat; dims = 1))
    hi = vec(maximum(resid_mat; dims = 1))
    edittozerotol!(lo, simplex_tol)
    edittozerotol!(hi, simplex_tol)

    all_zero = (lo .== 0.0) .& (hi .== 0.0)
    all_pos  = (lo .>= 0.0) .& .!all_zero
    all_neg  = (hi .<= 0.0) .& .!all_zero

    if any(all_zero)
        tv = flagged_vars[findall(all_zero)]
        ok_var_mask[tv] .= false
    end

    if any(all_pos)
        cols_p = findall(all_pos)
        rm_ed = edittozerotol(resid_mat[:, cols_p], simplex_tol)
        rsum = vec(sum(rm_ed; dims = 2))
        tmp_mask .|= (rsum .> 0.0)
        for idx_local in findall(tmp_mask)
            ok_obs_state[flagged_sample[idx_local]] = Int8(0)
        end
        ok_var_mask[flagged_vars[cols_p]] .= false
    end

    if any(all_neg)
        cols_n = findall(all_neg)
        rm_ed = edittozerotol(resid_mat[:, cols_n], simplex_tol)
        rsum = vec(sum(rm_ed; dims = 2))
        tmp_mask .|= (rsum .< 0.0)
        for idx_local in findall(tmp_mask)
            ok_obs_state[flagged_sample[idx_local]] = Int8(0)
        end
        ok_var_mask[flagged_vars[cols_n]] .= false
    end

    # Trim flagged data if Test 1 dropped anything
    if !all(ok_var_mask)
        keep_r = findall(.!tmp_mask)
        keep_c = findall(ok_var_mask[flagged_vars])
        resid_mat = resid_mat[keep_r, keep_c]
        flagged_mask .&= ok_var_mask
        flagged_vars = findall(flagged_mask)
        flagged_sample = findall(==(Int8(1)), ok_obs_state)
    end

    if size(resid_mat, 2) > 1
        ok_sub = select_not_collinear(resid_mat, nothing)
        ok_var_mask[flagged_vars] .= false
        ok_var_mask[flagged_vars[ok_sub]] .= true
        resid_mat = resid_mat[:, ok_sub]
        flagged_mask .&= ok_var_mask
        flagged_vars = findall(flagged_mask)
    end

    # Test 2: modified Simplex
    if size(resid_mat, 2) > 1 || (size(resid_mat, 2) == 1 && !all(ok_var_mask))
        rc, simp_keep = simplex_flag_separated_obs(resid_mat; maxiter = simplex_maxiter, verbose = verbose)
        if rc != 0
            @warn "Simplex separation check did not converge (rc=$rc); proceeding without dropping remaining simplex candidates"
        elseif !all(simp_keep)
            for idx_local in findall(.!simp_keep)
                ok_obs_state[flagged_sample[idx_local]] = Int8(0)
            end
        end
    end

    keep_idx = findall(!=(Int8(0)), ok_obs_state)
    num_drop = n - length(keep_idx)
    restore_weights!()
    if num_drop == 0
        return 0, collect(1:n)
    end
    verbose >= 0 && println("(simplex method dropped $(fmt_commas(num_drop)) separated observation$(num_drop > 1 ? "s" : ""))")
    return num_drop, keep_idx
end

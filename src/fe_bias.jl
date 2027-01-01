# Analytical bias & cluster-robust SE corrections for 2-way and 3-way FE-PPML gravity models
# Exact port of ppml_fe_bias.ado v1.1 (Weidner & Zylkin, 2021, arXiv:1909.01327)

# Pan & Schreiber (1991) / Schulz (1933) Newton iteration matching rowmat_utils::rm_newtinv
function newton_pinv(A::AbstractMatrix{Float64}; maxiter::Int = 30, crit::Float64 = 1e-12)::Matrix{Float64}
    m, n = size(A)
    norm1 = opnorm(A, 1)
    norminf = opnorm(A, Inf)
    denom = norm1 * norminf
    if denom == 0.0 || !isfinite(denom)
        return zeros(Float64, n, m)
    end
    X = Matrix{Float64}(A') ./ denom
    twoI = Matrix{Float64}(2.0 * I, m, m)
    for _ in 1:maxiter
        AX = A * X
        X_next = X * (twoI - AX)
        if maximum(abs, X_next .- X) < crit
            return X_next
        end
        X = X_next
    end
    return X
end

function batch_inv(A::AbstractMatrix{Float64}, method::Symbol)::Matrix{Float64}
    if method == :pinv
        return pinv(A)
    else
        return newton_pinv(A; maxiter = 30, crit = 1e-12)
    end
end

"""
    ppml_fe_bias(y, X, i, j, t, lambda; ...)

Computes Weidner & Zylkin (2021) analytical bias corrections and leverage-adjusted
cluster-robust (or robust if T=1) variance-covariance matrix for two-way and three-way
FE-PPML gravity models.

Note: Like Stata's `ppml_fe_bias.ado`, this estimator is **unweighted** — it targets
standard unweighted 2-way/3-way gravity PPML (not `pweight`/`aweight`/`fweight`-weighted PPML).

Options:
- `beta`: optional prior PPML coefficient vector (length K) for `adj_beta = beta - bias` (3-way) or `beta` (2-way)
- `twoway = false`: set `true` for two-way model (`i#t`, `j#t` FEs; SE correction only)
- `approx = nothing`: `true`/`false`; if `nothing`, auto-enables `approx` in 3-way when `N_i*T + N_j*T > 1500`
- `exact = false`: force exact variance correction even when `N_i*T + N_j*T > 1500`
- `nosterr = false`: skip adjusted variance computation (3-way only)
- `inv_method = :newton`: `:newton` (matches Stata `rm_newtinv(A, 30, 1e-12)`) or `:pinv` (SVD Moore-Penrose)
- `tolerance = 1e-10`: HDFE demeaning tolerance for `X` weighted by `lambda`
"""
function ppml_fe_bias(y_in::AbstractVector{<:Real},
                      X_in::AbstractMatrix{<:Real},
                      i_in::AbstractVector,
                      j_in::AbstractVector,
                      t_in::AbstractVector,
                      lambda_in::AbstractVector{<:Real};
                      beta::Union{Nothing, AbstractVector{<:Real}} = nothing,
                      depvar::AbstractString = "y",
                      xvars::Union{Nothing, Vector{String}} = nothing,
                      i_name::AbstractString = "i",
                      j_name::AbstractString = "j",
                      t_name::AbstractString = "t",
                      twoway::Bool = false,
                      approx::Union{Nothing, Bool} = nothing,
                      exact::Bool = false,
                      nosterr::Bool = false,
                      inv_method::Symbol = :newton,
                      tolerance::Float64 = 1e-10,
                      verbose::Int = 0)::BiasResult

    n0 = length(y_in)
    y0 = Float64.(y_in)
    X0 = Float64.(X_in)
    lam0 = Float64.(lambda_in)
    K = size(X0, 2)
    @assert size(X0, 1) == n0 && length(i_in) == n0 && length(j_in) == n0 && length(t_in) == n0 && length(lam0) == n0
    x_names = xvars === nothing ? ["x$k" for k in 1:K] : copy(xvars)

    beta_vec = if beta !== nothing
        bv = Float64.(collect(beta))
        if length(bv) > K
            bv = bv[1:K]
        end
        bv
    else
        nothing
    end

    # Match ppml_fe_bias.ado lines 107-111: drop pairs with sum(lambda_ij)==0 and rows with lambda==0
    pair_raw, G_pair_raw = encode_interaction([collect(i_in), collect(j_in)])
    sum_lam_pair = zeros(Float64, G_pair_raw)
    @inbounds for r in 1:n0
        sum_lam_pair[pair_raw[r]] += lam0[r]
    end
    keep = BitVector(sum_lam_pair[pair_raw[r]] > 0.0 && lam0[r] > 0.0 for r in 1:n0)
    idx_keep = findall(keep)
    isempty(idx_keep) && error("No observations with positive lambda remain for ppml_fe_bias")

    y_k = y0[idx_keep]
    X_k = X0[idx_keep, :]
    lam_k = lam0[idx_keep]
    i_raw = i_in[idx_keep]
    j_raw = j_in[idx_keep]
    t_raw = t_in[idx_keep]
    n_obs = length(idx_keep)

    # Encode canonical IDs in sorted order of unique values (matching Stata's gegen group())
    function encode_sorted(v)
        uniq = sort(unique(v))
        mp = Dict(u => Int32(idx) for (idx, u) in enumerate(uniq))
        return Int32[mp[x] for x in v], length(uniq)
    end
    i_id, N_i = encode_sorted(i_raw)
    j_id, N_j = encode_sorted(j_raw)
    t_id, T = encode_sorted(t_raw)

    # Canonical pair ordering sorted by (i, j) matching Stata's hashsort i j t
    pair_keys = Tuple{Int32, Int32}[(i_id[r], j_id[r]) for r in 1:n_obs]
    uniq_pairs = sort(unique(pair_keys))
    NN = length(uniq_pairs)
    pair_map = Dict{Tuple{Int32, Int32}, Int32}(p => Int32(idx) for (idx, p) in enumerate(uniq_pairs))
    pair_id = Int32[pair_map[pk] for pk in pair_keys]
    i_short = Int[p[1] for p in uniq_pairs]
    j_short = Int[p[2] for p in uniq_pairs]

    # Decide approx vs exact vs twoway (matching lines 135-156)
    use_approx = if twoway
        false
    elseif exact
        false
    elseif approx !== nothing
        approx
    else
        (N_i * T + N_j * T) > 1500
    end
    use_nosterr = twoway ? false : nosterr

    # Weighted demeaning of X wrt FEs, weighted by lambda (matching hdfe [aw=lambda])
    fe_terms = if twoway
        [
            AbsorbTerm([i_id, t_id]; name = "i#t"),
            AbsorbTerm([j_id, t_id]; name = "j#t"),
        ]
    else
        [
            AbsorbTerm([i_id, t_id]; name = "i#t"),
            AbsorbTerm([j_id, t_id]; name = "j#t"),
            AbsorbTerm([i_id, j_id]; name = "i#j"),
        ]
    end
    h = init_hdfe(lam_k, fe_terms;
                  true_w = lam_k, weight_type = :aweight,
                  drop_singletons = false, check_fe_sep = false,
                  tolerance = tolerance, verbose = verbose)
    load_weights!(h, :aweight, "<lambda>", lam_k)
    demeaned_X = copy(X_k)
    partial_out!(h, demeaned_X; standardize = false, first_is_depvar = false, flush = true)

    # Full-rank check on demeaned X
    ok_vars = select_not_collinear(demeaned_X, lam_k)
    if length(ok_vars) < K
        error("The set of x variables ($(join(x_names, ", "))) is not of full rank after conditioning on the fixed effects.")
    end

    # Map into balanced NN × T panel representation (filling missing years with 0)
    y_mat = zeros(Float64, T, NN)
    lam_mat = zeros(Float64, T, NN)
    dX_arr = zeros(Float64, T, K, NN)
    sum_lam_ij = zeros(Float64, NN)
    sum_lam_it = zeros(Float64, T, N_i)
    sum_lam_jt = zeros(Float64, T, N_j)

    @inbounds for r in 1:n_obs
        p = pair_id[r]
        t = t_id[r]
        y_mat[t, p] = y_k[r]
        lam_mat[t, p] = lam_k[r]
        sum_lam_ij[p] += lam_k[r]
        sum_lam_it[t, i_short[p]] += lam_k[r]
        sum_lam_jt[t, j_short[p]] += lam_k[r]
        for k in 1:K
            dX_arr[t, k, p] = demeaned_X[r, k]
        end
    end

    e_mat = y_mat .- lam_mat

    # Expected Hessian W = (1/NN) * sum_p X_p' * diag(lam_p) * X_p
    W = zeros(Float64, K, K)
    @inbounds for p in 1:NN
        for k2 in 1:K, k1 in 1:K
            s = 0.0
            for t in 1:T
                s += lam_mat[t, p] * dX_arr[t, k1, p] * dX_arr[t, k2, p]
            end
            W[k1, k2] += s
        end
    end
    W ./= NN
    invW, _ = invsym_sweep(W)
    V_X = invW ./ NN

    # Original clustered/robust VCE (no leverage correction)
    function compute_vcov_from_SS(SS_arr::Array{Float64, 3})::Matrix{Float64}
        OMEGA = zeros(Float64, K, K)
        @inbounds for p in 1:NN
            # tmp = SS_p * X_p (T x K)
            for k2 in 1:K, k1 in 1:K
                s = 0.0
                for t in 1:T
                    tx = 0.0
                    for r in 1:T
                        tx += SS_arr[t, r, p] * dX_arr[r, k2, p]
                    end
                    s += dX_arr[t, k1, p] * tx
                end
                OMEGA[k1, k2] += s
            end
        end
        OMEGA ./= NN
        V = (1.0 / NN) .* (invW * OMEGA * invW)
        V .*= (NN / (NN - 1))
        @inbounds for k2 in 1:K, k1 in k2+1:K
            m = 0.5 * (V[k1, k2] + V[k2, k1])
            V[k1, k2] = m
            V[k2, k1] = m
        end
        return V
    end

    # Outer product of scores SS_ij (T x T x NN)
    SS_arr = zeros(Float64, T, T, NN)
    @inbounds for p in 1:NN
        for s in 1:T, t in 1:T
            SS_arr[t, s, p] = e_mat[t, p] * e_mat[s, p]
        end
    end
    V_orig = compute_vcov_from_SS(SS_arr)
    orig_se = sqrt.(max.(diag(V_orig), 0.0))

    # xVx blocks (T x T x NN): x_p * V_X * x_p'
    xVx_arr = zeros(Float64, T, T, NN)
    @inbounds for p in 1:NN
        # XV = X_p * V_X
        for s in 1:T, t in 1:T
            acc = 0.0
            for k2 in 1:K
                vx_tk2 = 0.0
                for k1 in 1:K
                    vx_tk2 += dX_arr[t, k1, p] * V_X[k1, k2]
                end
                acc += vx_tk2 * dX_arr[s, k2, p]
            end
            xVx_arr[t, s, p] = acc
        end
    end

    I_T = Matrix{Float64}(I, T, T)

    if twoway
        # ------------------------------------------------------------------
        # TWO-WAY SE CORRECTION (twowayse_correction in ppml_fe_bias.ado)
        # ------------------------------------------------------------------
        dVd_arr = zeros(Float64, T, T, NN)
        # Block-diagonal across time t (exact mathematical match to joint V_FE)
        for t in 1:T
            # Active i and j levels with positive lambda in period t
            i_active = [ii for ii in 1:N_i if sum_lam_it[t, ii] > 0.0]
            j_active = [jj for jj in 1:N_j if sum_lam_jt[t, jj] > 0.0]
            ni_t = length(i_active)
            nj_t = length(j_active)
            F_t = ni_t + nj_t
            F_t == 0 && continue
            imap = Dict(ii => idx for (idx, ii) in enumerate(i_active))
            jmap = Dict(jj => ni_t + idx for (idx, jj) in enumerate(j_active))

            A_t = zeros(Float64, F_t, F_t)
            @inbounds for p in 1:NN
                lp = lam_mat[t, p]
                lp == 0.0 && continue
                ri = imap[i_short[p]]
                rj = jmap[j_short[p]]
                A_t[ri, ri] += lp
                A_t[rj, rj] += lp
                A_t[ri, rj] += lp
                A_t[rj, ri] += lp
            end
            VFE_t, _ = invsym_sweep(A_t)
            @inbounds for p in 1:NN
                lam_mat[t, p] == 0.0 && continue
                ri = imap[i_short[p]]
                rj = jmap[j_short[p]]
                dVd_arr[t, t, p] = VFE_t[ri, ri] + VFE_t[rj, rj] + 2.0 * VFE_t[ri, rj]
            end
        end

        SSh_arr = zeros(Float64, T, T, NN)
        Threads.@threads for p in 1:NN
            Lp = copy(I_T)
            @inbounds for s in 1:T, t in 1:T
                Lp[t, s] -= lam_mat[t, p] * (xVx_arr[t, s, p] + dVd_arr[t, s, p])
            end
            Linv = batch_inv(Lp, inv_method)
            mul!(view(SSh_arr, :, :, p), Linv, view(SS_arr, :, :, p))
        end

        V_adj = compute_vcov_from_SS(SSh_arr)
        se_adj = sqrt.(max.(diag(V_adj), 0.0))
        bias_zero = zeros(Float64, K)
        adj_b = beta_vec === nothing ? nothing : copy(beta_vec)

        return BiasResult(
            String(depvar), x_names, String(i_name), String(j_name), String(t_name),
            true, false, false, inv_method,
            beta_vec, bias_zero, adj_b, orig_se, se_adj, V_adj, V_orig,
            W, zeros(K), zeros(K), 0.0, 0.0, 0.0, 0.0,
            n_obs, NN, N_i, N_j, T
        )
    end

    # ------------------------------------------------------------------
    # THREE-WAY ANALYTICAL BIAS & VARIANCE CORRECTION
    # ------------------------------------------------------------------
    theta_ij = zeros(Float64, T, NN)
    theta_it = zeros(Float64, T, NN)
    theta_jt = zeros(Float64, T, NN)
    H_arr = zeros(Float64, T, T, NN)

    @inbounds for p in 1:NN
        sij = sum_lam_ij[p]
        ip = i_short[p]
        jp = j_short[p]
        for t in 1:T
            l = lam_mat[t, p]
            theta_ij[t, p] = sij > 0.0 ? l / sij : 0.0
            sit = sum_lam_it[t, ip]
            sjt = sum_lam_jt[t, jp]
            theta_it[t, p] = sit > 0.0 ? l / sit : 0.0
            theta_jt[t, p] = sjt > 0.0 ? l / sjt : 0.0
        end
        for s in 1:T, t in 1:T
            H_arr[t, s, p] = (-theta_ij[t, p] * theta_ij[s, p] + (t == s ? theta_ij[t, p] : 0.0)) * sij
        end
    end

    # Sum H_ij and SS_ij over i and over j
    H_i = zeros(Float64, T, T, N_i)
    H_j = zeros(Float64, T, T, N_j)
    SS_i = zeros(Float64, T, T, N_i)
    SS_j = zeros(Float64, T, T, N_j)
    @inbounds for p in 1:NN
        ip = i_short[p]
        jp = j_short[p]
        for s in 1:T, t in 1:T
            H_i[t, s, ip] += H_arr[t, s, p]
            H_j[t, s, jp] += H_arr[t, s, p]
            SS_i[t, s, ip] += SS_arr[t, s, p]
            SS_j[t, s, jp] += SS_arr[t, s, p]
        end
    end

    H_i_inv = zeros(Float64, T, T, N_i)
    H_j_inv = zeros(Float64, T, T, N_j)
    Threads.@threads for ii in 1:N_i
        H_i_inv[:, :, ii] = batch_inv(view(H_i, :, :, ii), inv_method)
    end
    Threads.@threads for jj in 1:N_j
        H_j_inv[:, :, jj] = batch_inv(view(H_j, :, :, jj), inv_method)
    end

    # Variance correction (if !use_nosterr)
    V_adj = nothing
    se_adj = nothing
    if !use_nosterr
        SSh_arr = zeros(Float64, T, T, NN)
        if use_approx
            # Exact algebraic simplification of the 13-term temp_DDDD in ppml_fe_bias.ado lines 470-515
            Threads.@threads for p in 1:NN
                DDDD = zeros(Float64, T, T)
                @inbounds begin
                    # Precompute column sums across r for lines 504-512
                    sum_ij_it = 0.0
                    sum_ij_jt = 0.0
                    sum_ij_it_jt = 0.0
                    for r in 1:T
                        tij = theta_ij[r, p]
                        tit = theta_it[r, p]
                        tjt = theta_jt[r, p]
                        sum_ij_it += tij * tit
                        sum_ij_jt += tij * tjt
                        sum_ij_it_jt += tij * tit * tjt
                    end
                    for s in 1:T
                        tij_s = theta_ij[s, p]
                        tit_s = theta_it[s, p]
                        tjt_s = theta_jt[s, p]
                        base_s = -tij_s + tij_s * tit_s + tij_s * tjt_s - tij_s * tjt_s * tit_s -
                                 sum_ij_it * tij_s - sum_ij_jt * tij_s + sum_ij_it_jt * tij_s
                        for t in 1:T
                            tit_t = theta_it[t, p]
                            tjt_t = theta_jt[t, p]
                            val = base_s + tit_t * tij_s + tjt_t * tij_s - tjt_t * tit_t * tij_s
                            if t == s
                                val += -tit_t - tjt_t + tjt_t * tit_t
                            end
                            DDDD[t, s] = val
                        end
                    end
                    # lev_correction = I_T - (-DDDD' + H_p * xVx_p)
                    Lp = I_T .+ DDDD' .- view(H_arr, :, :, p) * view(xVx_arr, :, :, p)
                end
                Linv = batch_inv(Lp, inv_method)
                mul!(view(SSh_arr, :, :, p), Linv, view(SS_arr, :, :, p))
            end
        else
            # Exact variance correction: build A = sum_p d_p' H_p d_p of size (N_i*T + N_j*T)^2
            F = (N_i + N_j) * T
            A = zeros(Float64, F, F)
            off_j = N_i * T
            @inbounds for p in 1:NN
                bi = (i_short[p] - 1) * T
                bj = off_j + (j_short[p] - 1) * T
                for s in 1:T, t in 1:T
                    hval = H_arr[t, s, p]
                    A[bi + t, bi + s] += hval
                    A[bj + t, bj + s] += hval
                    A[bi + t, bj + s] += hval
                    A[bj + t, bi + s] += hval
                end
            end
            V_FE, _ = invsym_sweep(A)

            # Extract diagonal T×T blocks dVd_p = d_p * V_FE * d_p' (matching d_ijt = d_tilde :> 0)
            Threads.@threads for p in 1:NN
                dVd_p = zeros(Float64, T, T)
                bi = (i_short[p] - 1) * T
                bj = off_j + (j_short[p] - 1) * T
                @inbounds for s in 1:T
                    ms = (1.0 - theta_ij[s, p]) > 0.0
                    !ms && continue
                    for t in 1:T
                        mt = (1.0 - theta_ij[t, p]) > 0.0
                        !mt && continue
                        dVd_p[t, s] = V_FE[bi + t, bi + s] + V_FE[bi + t, bj + s] +
                                      V_FE[bj + t, bi + s] + V_FE[bj + t, bj + s]
                    end
                end
                Lp = I_T .- view(H_arr, :, :, p) * (view(xVx_arr, :, :, p) .+ dVd_p)
                Linv = batch_inv(Lp, inv_method)
                mul!(view(SSh_arr, :, :, p), Linv, view(SS_arr, :, :, p))
            end
        end
        V_adj = compute_vcov_from_SS(SSh_arr)
        se_adj = sqrt.(max.(diag(V_adj), 0.0))
    end

    # Compute analytical bias terms B1, B2, D1, D2
    B = zeros(Float64, K)
    D = zeros(Float64, K)
    B1_mat = zeros(Float64, N_i, K)
    B2_mat = zeros(Float64, N_i, K)
    D1_mat = zeros(Float64, N_j, K)
    D2_mat = zeros(Float64, N_j, K)

    for k in 1:K
        xHS_i = zeros(Float64, T, T, N_i)
        xHS_j = zeros(Float64, T, T, N_j)
        xG_i  = zeros(Float64, T, T, N_i)
        xG_j  = zeros(Float64, T, T, N_j)

        @inbounds for p in 1:NN
            ip = i_short[p]
            jp = j_short[p]
            for t in 1:T
                # (H_p * x_p)[t]
                hx_t = 0.0
                for s in 1:T
                    hx_t += H_arr[t, s, p] * dX_arr[s, k, p]
                end
                et = e_mat[t, p]
                for s in 1:T
                    # xHS_p[t, s] = (H_p * x_p)[s] * e_p[t]  (matches lines 663-664: tempHx # J(T,1,1) :* e)
                    hx_s = 0.0
                    for r in 1:T
                        hx_s += H_arr[s, r, p] * dX_arr[r, k, p]
                    end
                    val_xhs = hx_s * et
                    xHS_i[t, s, ip] += val_xhs
                    xHS_j[t, s, jp] += val_xhs

                    # xG_p[t, s] = -(H_p[t,s]*x_p[t] + H_p[s,t]*x_p[s])  (matches lines 675-676)
                    val_xg = -(H_arr[t, s, p] * dX_arr[t, k, p] + H_arr[s, t, p] * dX_arr[s, k, p])
                    xG_i[t, s, ip] += val_xg
                    xG_j[t, s, jp] += val_xg
                end
            end
        end

        @inbounds for ii in 1:N_i
            Hi_inv = view(H_i_inv, :, :, ii)
            B1_mat[ii, k] = tr(view(xHS_i, :, :, ii) * Hi_inv)
            B2_mat[ii, k] = tr(Hi_inv * view(xG_i, :, :, ii) * Hi_inv * view(SS_i, :, :, ii))
        end
        @inbounds for jj in 1:N_j
            Hj_inv = view(H_j_inv, :, :, jj)
            D1_mat[jj, k] = tr(view(xHS_j, :, :, jj) * Hj_inv)
            D2_mat[jj, k] = tr(Hj_inv * view(xG_j, :, :, jj) * Hj_inv * view(SS_j, :, :, jj))
        end

        B[k] = -(1.0 / N_i) * sum(view(B1_mat, :, k)) + (1.0 / (2.0 * N_i)) * sum(view(B2_mat, :, k))
        D[k] = -(1.0 / N_j) * sum(view(D1_mat, :, k)) + (1.0 / (2.0 * N_j)) * sum(view(D2_mat, :, k))
    end

    N_j_1 = NN / N_i
    N_i_1 = NN / N_j
    bias_vec = invW * (((N_i / (N_i - 1)) .* B) ./ N_j_1 .+ ((N_j / (N_j - 1)) .* D) ./ N_i_1)
    adj_b = beta_vec === nothing ? nothing : (beta_vec .- bias_vec)

    return BiasResult(
        String(depvar), x_names, String(i_name), String(j_name), String(t_name),
        false, use_approx, use_nosterr, inv_method,
        beta_vec, bias_vec, adj_b, orig_se, se_adj, V_adj, V_orig,
        W, B, D, -sum(B1_mat), sum(B2_mat) / 2.0, -sum(D1_mat), sum(D2_mat) / 2.0,
        n_obs, NN, N_i, N_j, T
    )
end

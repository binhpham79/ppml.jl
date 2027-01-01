# Variance-Covariance Estimation (Robust & Multi-way Clustering)
# Mirrors reghdfe_robust, reghdfe_cluster, reghdfe_extend_b_and_inv_xx, and reghdfe_fix_psd

# Generate all combinations of size q from 1:Q
function combinations_idx(Q::Int, q::Int)::Vector{Vector{Int}}
    res = Vector{Vector{Int}}()
    buf = Vector{Int}(undef, q)
    function rec(start::Int, depth::Int)
        if depth > q
            push!(res, copy(buf))
            return
        end
        max_s = Q - (q - depth)
        for i in start:max_s
            buf[depth] = i
            rec(i + 1, depth + 1)
        end
    end
    rec(1, 1)
    return res
end

# Cameron, Gelbach & Miller (2011) PSD fix for multi-way clustered VCE
# When report_constant=true (matching reghdfe v6), repairs the slope submatrix
# independently so the tiny _cons variance does not distort slope eigenvalues.
function fix_psd!(V::Matrix{Float64}; report_constant::Bool = false)::Bool
    k = size(V, 1)
    @inbounds for j in 1:size(V, 2), i in j+1:k
        v = 0.5 * (V[i, j] + V[j, i])
        V[i, j] = v
        V[j, i] = v
    end
    k == 0 && return false
    use_backup = report_constant && k > 1
    V_backup = use_backup ? copy(V[1:(k - 1), 1:(k - 1)]) : zeros(Float64, 0, 0)
    eig = eigen(Symmetric(V))
    if minimum(eig.values) < 0.0
        vals = max.(eig.values, 0.0)
        fixed = eig.vectors * Diagonal(vals) * eig.vectors'
        @inbounds for j in 1:k, i in 1:k
            V[i, j] = 0.5 * (fixed[i, j] + fixed[j, i])
        end
        if use_backup
            fix_psd!(V_backup; report_constant = false)
            V[1:(k - 1), 1:(k - 1)] = V_backup
        end
        return true
    end
    return false
end

# Accumulate cluster meat matrix S' * S for a single grouping (codes 1..G)
function cluster_meat(scores::Matrix{Float64}, codes::Vector{Int32}, G::Int)::Matrix{Float64}
    N, m = size(scores)
    S = zeros(Float64, G, m)
    @inbounds for j in 1:m, i in 1:N
        S[codes[i], j] += scores[i, j]
    end
    return quadcross(S, S)
end

"""
    compute_vce(Xt, X_kept_means, irls_w, resid_raw, true_w, weight_type,
                b_kept, mean_eta, cluster_codes, cluster_G, df_a)

Computes `[b_kept; cons]`, full `(k+1)×(k+1)` covariance matrix `V`,
`kept_idx`, `rank`, `chi2`, `n_clust`, `df_resid`, and `psd_fixed`.
All inputs are on the standardized scale (rescaling happens in `irls.jl`).
"""
function compute_vce(Xt::Matrix{Float64},
                     means_x::Vector{Float64},
                     irls_w::Vector{Float64},
                     y_minus_mu::Vector{Float64},
                     true_w::Union{Nothing, Vector{Float64}},
                     weight_type::Symbol,
                     b_in::Vector{Float64},
                     mean_eta::Float64,
                     cluster_codes::Vector{Vector{Int32}},
                     cluster_G::Vector{Int},
                     df_a::Int)
    N, k = size(Xt)
    N_eff = (weight_type == :fweight && true_w !== nothing) ? quadsum(true_w) : Float64(N)
    sw = quadsum(irls_w)

    # Bread for slopes via invsym_sweep (matches reghdfe_rmcoll)
    if k > 0
        xx = quadcross(Xt, irls_w, Xt)
        inv_xx, kept = reghdfe_rmcoll(xx)
        rnk = length(kept)
    else
        inv_xx = zeros(Float64, 0, 0)
        kept = Int[]
        rnk = 0
    end

    # Extend b and inv_xx with _cons (exact mirror of reghdfe_extend_b_and_inv_xx)
    b_cons = k > 0 ? mean_eta - dot(means_x, b_in) : mean_eta
    b_ext = vcat(b_in, b_cons)
    if k > 0
        side = -(inv_xx * means_x)
        corner = (1.0 / sw) + dot(means_x, -side)
        D = Matrix{Float64}(undef, k + 1, k + 1)
        D[1:k, 1:k] = inv_xx
        D[1:k, k + 1] = side
        D[k + 1, 1:k] = side'
        D[k + 1, k + 1] = corner
    else
        D = fill(1.0 / sw, 1, 1)
    end

    # Design matrix used for meat: [Xt .+ means_x', 1] (matches reghdfe5.mata line 2627)
    just_X = Matrix{Float64}(undef, N, k + 1)
    @inbounds for j in 1:k
        mj = means_x[j]
        for i in 1:N
            just_X[i, j] = Xt[i, j] + mj
        end
    end
    @inbounds for i in 1:N
        just_X[i, k + 1] = 1.0
    end

    # Observation-level score multiplier: true_w * (y - mu)
    score_mult = if true_w === nothing
        y_minus_mu
    else
        true_w .* y_minus_mu
    end

    Q = length(cluster_codes)
    psd_fixed = false
    n_clust = nothing
    df_r = N_eff - Float64(rnk) - Float64(df_a)

    if Q == 0
        # Robust VCE (glm asymptotic dof_adj = N / (N - 1))
        dof_adj = N_eff > 1.0 ? (N_eff / (N_eff - 1.0)) : 1.0
        if weight_type == :fweight && true_w !== nothing
            rw = true_w .* (y_minus_mu .^ 2)
            meat = quadcross(just_X, rw, just_X)
        else
            scores = just_X .* score_mult
            meat = quadcross(scores, scores)
        end
        V = dof_adj .* (D * meat * D)
    else
        # Multi-way clustering (2^Q - 1 inclusion-exclusion formula)
        scores = just_X .* score_mult
        meat = zeros(Float64, k + 1, k + 1)
        for q in 1:Q
            sgn = isodd(q) ? 1.0 : -1.0
            for subset in combinations_idx(Q, q)
                if q == 1
                    idx = subset[1]
                    meat .+= sgn .* cluster_meat(scores, cluster_codes[idx], cluster_G[idx])
                else
                    cols = [cluster_codes[idx] for idx in subset]
                    jc, jG = encode_interaction(cols)
                    meat .+= sgn .* cluster_meat(scores, jc, jG)
                end
            end
        end
        nc_min = minimum(cluster_G)
        n_clust = nc_min
        dof_adj = nc_min > 1 ? (Float64(nc_min) / Float64(nc_min - 1)) : 1.0
        V = dof_adj .* (D * meat * D)
        if Q > 1
            psd_fixed = fix_psd!(V)
        end
        df_r = min(df_r, Float64(nc_min - 1))
    end

    # Symmetrize V
    @inbounds for j in 1:(k + 1), i in (j + 1):(k + 1)
        v = 0.5 * (V[i, j] + V[j, i])
        V[i, j] = v
        V[j, i] = v
    end

    # Wald chi2 on kept slope variables
    chi2 = NaN
    if rnk > 0
        Vk = V[kept, kept]
        inv_Vk, kept_v = invsym_sweep(Vk)
        if length(kept_v) == rnk && all(kept_v)
            bk = b_ext[kept]
            chi2 = dot(bk, inv_Vk * bk)
        end
    end

    # Zero out any non-finite V
    if any(!isfinite, V)
        V .= 0.0
    end

    return b_ext, V, kept, rnk, chi2, n_clust, df_r, psd_fixed
end

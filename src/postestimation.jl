# Post-estimation predictions mirroring ppmlhdfe_p.ado (all 11 options)

"""
    predict(res::PPMLResult, what::Symbol = :mu; X_new = nothing)

Supported values for `what` (matching Stata's `predict` after `ppmlhdfe`):
- `:mu`       — predicted conditional mean `exp(xb + d + offset)` (default)
- `:eta`      — linear predictor `xb + d + offset` (alias `:xbd`)
- `:xbd`      — linear predictor `xb + d + offset`
- `:xb`       — linear predictor without fixed effects `X * b + _cons` (+ offset)
- `:stdp`     — standard error of `xb` (`sqrt(diag(X_1 * V * X_1'))`)
- `:d`        — sum of estimated fixed effects (requires `d = true`)
- `:deviance` — deviance residual `2 * (y > 0 ? mu - y + y*log(y/mu) : mu)`
- `:response` — response residual `y - mu`
- `:pearson`  — Pearson residual `(y - mu) / sqrt(mu)`
- `:anscombe` — Anscombe residual `1.5 * (y^(2/3) - mu^(2/3)) / mu^(1/6)`
- `:scores`   — score residual `y - mu`
- `:working`  — working residual `(y - mu) / mu`
"""
function predict(res::PPMLResult, what::Symbol = :mu;
                 X_new::Union{Nothing, AbstractMatrix{<:Real}} = nothing)::Vector{Float64}
    k = length(res.coef) - 1
    beta = res.coef[1:k]
    cons = res.cons
    X = X_new === nothing ? res.X : Float64.(X_new)
    n = size(X, 1)

    xb = k > 0 ? (X * beta .+ cons) : fill(cons, n)

    if what == :xb
        return xb
    elseif what == :stdp
        X1 = hcat(X, ones(Float64, n))
        v = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            xi = view(X1, i, :)
            s = 0.0
            for c in 1:(k + 1), r in 1:(k + 1)
                s += xi[r] * res.vcov[r, c] * xi[c]
            end
            v[i] = sqrt(max(s, 0.0))
        end
        return v
    end

    if X_new !== nothing
        error("predict(:$what) with X_new is only supported for :xb and :stdp")
    end

    if !res.noabsorb && res.d === nothing && what in (:d, :eta, :xbd, :mu, :deviance, :response, :pearson, :anscombe, :scores, :working)
        # Fallback cleanly to stored eta/mu when d wasn't requested
        if what == :d
            error("predict(:d) requires fitting ppmlhdfe with d = true")
        end
        eta = res.eta
        mu = res.mu
    else
        d_vec = res.noabsorb ? zeros(Float64, n) : res.d
        if what == :d
            return copy(d_vec)
        end
        off = isempty(res.offset) ? 0.0 : res.offset
        eta = xb .+ d_vec .+ off
        mu = exp.(clamp.(eta, -700.0, 700.0))
    end

    if what == :eta || what == :xbd
        return copy(eta)
    elseif what == :mu
        return copy(mu)
    elseif what == :deviance
        y = res.y
        return [2.0 * (y[i] > 0.0 ? (mu[i] - y[i] + y[i] * log(y[i] / mu[i])) : mu[i]) for i in 1:n]
    elseif what == :response || what == :scores
        return res.y .- mu
    elseif what == :pearson
        return (res.y .- mu) ./ sqrt.(mu)
    elseif what == :anscombe
        y = res.y
        return [1.5 * (y[i]^(2/3) - mu[i]^(2/3)) / mu[i]^(1/6) for i in 1:n]
    elseif what == :working
        return (res.y .- mu) ./ mu
    else
        error("unknown predict option: :$what")
    end
end

"""
    predict(res::RegHDFEResult, what::Symbol = :xbd; X_new = nothing)

Supported values for `what` (matching Stata's `predict` after `reghdfe`):
- `:xbd`       — linear prediction including absorbed fixed effects `xb + d` (default)
- `:xb`        — linear prediction without fixed effects `X * b (+ _cons)`
- `:d`         — sum of estimated fixed effects (requires `d = true`)
- `:residuals` — residuals `y - xbd` (aliases `:resid`, `:response`)
- `:stdp`      — standard error of `xb` (`sqrt(diag(X_1 * V * X_1'))`)
"""
function predict(res::RegHDFEResult, what::Symbol = :xbd;
                 X_new::Union{Nothing, AbstractMatrix{<:Real}} = nothing)::Vector{Float64}
    k = length(res.coef) - (res.has_intercept ? 1 : 0)
    beta = view(res.coef, 1:k)
    cons = res.has_intercept ? res.cons : 0.0
    X = X_new === nothing ? res.X : Float64.(X_new)
    n = size(X, 1)

    xb = k > 0 ? (X * beta .+ cons) : fill(cons, n)

    if what == :xb
        return xb
    elseif what == :stdp
        X1 = res.has_intercept ? hcat(X, ones(Float64, n)) : X
        dim = size(X1, 2)
        v = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            xi = view(X1, i, :)
            s = 0.0
            for c in 1:dim, r in 1:dim
                s += xi[r] * res.vcov[r, c] * xi[c]
            end
            v[i] = sqrt(max(s, 0.0))
        end
        return v
    end

    if X_new !== nothing
        error("predict(:$what) with X_new is only supported for :xb and :stdp")
    end

    if what == :residuals || what == :resid || what == :response
        return copy(res.resid)
    elseif what == :d
        if res.noabsorb
            return zeros(Float64, n)
        elseif res.d === nothing
            error("predict(:d) requires fitting reghdfe with d = true")
        end
        return copy(res.d)
    elseif what == :xbd
        return res.y .- res.resid
    else
        error("unknown predict option for RegHDFEResult: :$what (use :xbd, :xb, :d, :residuals, or :stdp)")
    end
end

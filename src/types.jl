# Core data structures for PPMLHDFE and PPML_FE_BIAS

"""
    Factor

Represents a single categorical fixed effect (possibly an interaction of multiple
columns), optionally with absorbed continuous slopes (e.g. `i.id#c.t` or `i.id##c.t`).
Observations are stored both by original index (`levels`) and sorted by level
(`order`, `info` = CSR offsets) for cache-friendly, lock-free projections.
"""
mutable struct Factor
    name::String
    varnames::Vector{String}
    levels::Vector{Int32}          # length N, values in 1..num_levels
    num_levels::Int
    counts::Vector{Int}            # unweighted count per level (length num_levels)
    order::Vector{Int}             # permutation sorting obs by level
    inv_order::Vector{Int}         # inverse permutation
    info::Vector{Int}              # CSR offsets, length num_levels + 1

    # Absorbed intercept / slopes
    has_intercept::Bool
    slope_names::Vector{String}
    slopes_raw::Matrix{Float64}    # N x num_slopes (original order, unstandardized)
    slopes_sorted::Matrix{Float64} # N x num_slopes (sorted by `order`, standardized)
    slope_stdevs::Vector{Float64}  # length num_slopes

    # Weight-dependent caches
    has_weights::Bool
    w_sorted::Vector{Float64}
    weighted_counts::Vector{Float64}
    slope_means::Matrix{Float64}       # num_levels x num_slopes (if has_intercept)
    inv_xx::Vector{Matrix{Float64}}    # num_levels matrices of size (S x S)

    # Alpha storage (for savefe)
    alphas::Matrix{Float64}
    tmp_alphas::Matrix{Float64}
end

"""
    BipartiteGraph

Used for exact mobility-group / connected-component counting and optional 1-core pruning
between two intercept-only fixed effects.
"""
mutable struct BipartiteGraph
    n1::Int
    n2::Int
    num_subgraphs::Int
    subgraph_id::Vector{Int32}
    # 1-core pruning state
    pruned::Bool
    keep_obs::BitVector
    drop_order::Vector{Int} # observations pruned in order
    drop_fe::Vector{Int8}   # 1 or 2: which side was degree-1
    drop_lvl::Vector{Int32} # level pruned
end

"""
    HDFEObject

Mirror of `reghdfe5.mata`'s `FixedEffects` class supporting:
- Multiple categorical FEs and interactions
- Absorbed continuous slopes (`i.fe#c.z`, `i.fe##c.z`)
- Multiple transforms (`:symmetric_kaczmarz`, `:kaczmarz`, `:cimmino`)
- Multiple accelerations (`:conjugate_gradient`, `:steepest_descent`, `:aitken`, `:hybrid`, `:none`)
- Optional 1-core mobility metadata initialization (`prune=true` for 2 intercept-only FEs; does not perform full graph reduction)
- Exact DoF accounting (cluster nesting, pairwise/firstpair/none)
- Fixed-effect recovery (`store_alphas`)
"""
mutable struct HDFEObject
    factors::Vector{Factor}
    absvars::Vector{String}
    extended_absvars::Vector{String}
    noabsorb::Bool

    # Sample tracking relative to original full dataset
    n_full::Int
    sample::Vector{Int}            # indices into original 1..n_full
    drop_singletons::Bool
    num_singletons::Int
    num_fe_separated::Int          # dropped by fe separation (sum y == 0 in FE group)

    # Weights
    has_weights::Bool
    weight_type::Symbol            # :none, :fweight, :pweight, :aweight, :iweight
    weight_var::String
    weight::Vector{Float64}        # current working weights (length N)

    # Solver options
    transform::Symbol              # :symmetric_kaczmarz, :kaczmarz, :cimmino
    acceleration::Symbol           # :conjugate_gradient, :steepest_descent, :aitken, :hybrid, :none
    tolerance::Float64
    maxiter::Int
    accel_start::Int
    accel_freq::Int
    min_ok::Int
    prune::Bool
    bg::Union{Nothing, BipartiteGraph}
    prune_g1::Int
    prune_g2::Int
    num_pruned::Int

    # Runtime state
    converged::Int
    iteration_count::Int
    accuracy::Float64
    storing_alphas::Bool
    save_fe::BitVector
    verbose::Int

    # DoF accounting
    dofadjustments::Vector{Symbol} # e.g. [:clusters, :pairwise, :continuous]
    doflist_K::Vector{Int}
    doflist_M::Vector{Int}
    doflist_exact::BitVector
    doflist_nested::BitVector
    df_a::Int
    df_a_initial::Int
    df_a_redundant::Int
    df_a_nested::Int
    G_extended::Int
end

"""
    AbsorbTerm

Structured specification for one absorbed fixed effect term:
- `ids`: vector of categorical ID vectors (interacted if length > 1)
- `name`: display label (e.g. `"exp#year"`)
- `has_intercept`: true for `i.fe` or `i.fe##c.z`, false for `i.fe#c.z`
- `slopes`: vector of continuous slope vectors
- `slope_names`: names of continuous slope variables
- `save_target`: optional name for saving FE estimates (`newvar=absvar`)
"""
struct AbsorbTerm
    ids::Vector{Vector}
    name::String
    has_intercept::Bool
    slopes::Vector{Matrix{Float64}}
    slope_names::Vector{String}
    save_target::String
end

function AbsorbTerm(id::AbstractVector; name::AbstractString = "fe",
                    has_intercept::Bool = true,
                    slopes::AbstractMatrix{<:Real} = zeros(Float64, length(id), 0),
                    slope_names::Vector{String} = String[],
                    save_target::AbstractString = "")
    sl = Matrix{Float64}(slopes)
    AbsorbTerm([collect(id)], String(name), has_intercept,
               size(sl, 2) == 0 ? Matrix{Float64}[] : [sl],
               slope_names, String(save_target))
end

function AbsorbTerm(ids::Vector{<:AbstractVector}; name::AbstractString = "fe",
                    has_intercept::Bool = true,
                    slopes::AbstractMatrix{<:Real} = zeros(Float64, length(ids[1]), 0),
                    slope_names::Vector{String} = String[],
                    save_target::AbstractString = "")
    sl = Matrix{Float64}(slopes)
    AbsorbTerm([collect(v) for v in ids], String(name), has_intercept,
               size(sl, 2) == 0 ? Matrix{Float64}[] : [sl],
               slope_names, String(save_target))
end

"""
    DoFRow

One row of the absorbed degrees-of-freedom table.
"""
struct DoFRow
    name::String
    categories::Int
    redundant::Int
    coefs::Int
    exact::Bool
    nested::Bool
end

"""
    PPMLResult

Complete estimation output mirroring Stata's `ppmlhdfe` `e()` stored results.
"""
struct PPMLResult
    # Coefficients & inference (including omitted vars as 0, and _cons at end)
    varnames::Vector{String}       # full X names (incl. omitted) + "_cons"
    coef::Vector{Float64}          # length K_full + 1 (last is _cons)
    se::Vector{Float64}            # length K_full + 1
    vcov::Matrix{Float64}          # (K_full + 1) x (K_full + 1)
    omitted::BitVector             # length K_full + 1 (true if collinear/omitted)
    cons::Float64
    se_cons::Float64

    # Sample & fit diagnostics
    depvar::String
    nobs::Float64                  # e(N) (sum of weights for fweight, else row count)
    n_rows::Int                    # actual rows in estimation sample
    n_full::Int                    # e(N_full)
    num_singletons::Int            # e(num_singletons)
    num_separated::Int             # e(num_separated) (fe + simplex + relu + mu)
    rank::Int                      # e(rank)
    df_m::Int                      # e(df_m)
    df_resid::Float64              # e(df)
    deviance::Float64              # e(deviance)
    ll::Float64                    # e(ll)
    ll_0::Float64                  # e(ll_0)
    r2_p::Float64                  # e(r2_p)
    chi2::Float64                  # e(chi2)

    # Clustering & DoF
    vcetype::Symbol                # :robust or :cluster
    clustervars::Vector{String}
    n_clustervars::Int
    n_clust_list::Vector{Int}
    n_clust::Union{Nothing, Int}
    psd_fixed::Bool
    absvars::Vector{String}
    extended_absvars::Vector{String}
    dof::Vector{DoFRow}
    df_a::Int
    df_a_initial::Int
    df_a_redundant::Int
    df_a_nested::Int
    noabsorb::Bool

    # Weights & offset
    weight_type::Symbol
    offset_name::String

    # Convergence metadata
    iterations::Int                # e(ic)
    subiterations::Int             # e(ic2)
    converged::Bool                # e(converged)
    tolerance::Float64
    separation::Vector{Symbol}
    separation_counts::Dict{Symbol, Int}

    # Stored estimation-sample vectors (for predict() and ppml_fe_bias())
    sample::Vector{Int}            # indices in original data (1..n_full)
    y::Vector{Float64}             # unstandardized y on estimation sample
    X::Matrix{Float64}             # unstandardized X (all K_full cols) on estimation sample
    offset::Vector{Float64}        # empty if no offset
    true_w::Vector{Float64}        # length 1 ([1.0]) if unweighted, else length n_rows
    eta::Vector{Float64}           # linear predictor xbd + offset on estimation sample
    mu::Vector{Float64}            # predicted mean exp(eta)
    d::Union{Nothing, Vector{Float64}}              # sum of FEs (centered)
    fes::Union{Nothing, Dict{String, Matrix{Float64}}} # savefe columns
    hdfe_state::HDFEObject

    # Tagsep diagnostic mode
    tagsep::Union{Nothing, BitVector}
    zvar::Union{Nothing, Vector{Float64}}
end

"""
    BiasResult

Complete output of `ppml_fe_bias` mirroring Weidner & Zylkin (2021) / `ppml_fe_bias.ado`.
"""
struct BiasResult
    depvar::String
    xvars::Vector{String}
    i_name::String
    j_name::String
    t_name::String
    twoway::Bool
    approx::Bool
    nosterr::Bool
    inv_method::Symbol

    # Estimates
    beta::Union{Nothing, Vector{Float64}}
    bias::Vector{Float64}
    adj_beta::Union{Nothing, Vector{Float64}}
    orig_se::Vector{Float64}
    se::Union{Nothing, Vector{Float64}}
    vcov::Union{Nothing, Matrix{Float64}}
    orig_vcov::Matrix{Float64}

    # Intermediate theoretical objects
    W::Matrix{Float64}
    B::Vector{Float64}
    D::Vector{Float64}
    B1::Float64
    B2::Float64
    D1::Float64
    D2::Float64

    # Sample dimensions
    n_obs::Int
    n_panels::Int
    n_i::Int
    n_j::Int
    n_t::Int
end

"""
    RegHDFEResult

Complete estimation output mirroring Stata's `reghdfe` (`reghdfe5.mata`) `e()` stored results,
including linear finite-sample VCE adjustments (`:unadjusted`, `:robust`, `:cluster`, multi-way
clustering with CGM PSD fix), weights (`:none`, `:aweight`, `:pweight`, `:fweight`), exact DoF
accounting, goodness-of-fit statistics, and optional fixed-effect recovery (`d`, `savefe`).
"""
struct RegHDFEResult
    # Coefficients & inference (including omitted vars as 0, and _cons at end if has_intercept)
    varnames::Vector{String}
    coef::Vector{Float64}
    se::Vector{Float64}
    vcov::Matrix{Float64}
    omitted::BitVector
    cons::Float64
    se_cons::Float64
    has_intercept::Bool

    # Sample & fit diagnostics
    depvar::String
    nobs::Float64                  # e(N) (sum of weights for fweight, else row count)
    n_rows::Int                    # actual rows in estimation sample
    n_full::Int                    # e(N_full)
    num_singletons::Int            # e(num_singletons)
    rank::Int                      # e(rank)
    df_m::Int                      # e(df_m)
    df_resid::Float64              # e(df_r)
    r2::Float64                    # e(r2)
    r2_a::Float64                  # e(r2_a)
    r2_within::Float64             # e(r2_within)
    r2_a_within::Float64           # e(r2_a_within)
    rss::Float64                   # e(rss)
    tss::Float64                   # e(tss)
    tss_within::Float64            # e(tss_within)
    rmse::Float64                  # e(rmse)
    F::Float64                     # e(F)
    ll::Float64                    # e(ll)
    ll_0::Float64                  # e(ll_0)

    # VCE, clustering & DoF
    vcetype::Symbol                # :unadjusted, :robust, or :cluster
    clustervars::Vector{String}
    n_clustervars::Int
    n_clust_list::Vector{Int}
    n_clust::Union{Nothing, Int}
    psd_fixed::Bool
    absvars::Vector{String}
    extended_absvars::Vector{String}
    dof::Vector{DoFRow}
    df_a::Int
    df_a_initial::Int
    df_a_redundant::Int
    df_a_nested::Int
    noabsorb::Bool

    # Weights
    weight_type::Symbol
    weight_var::String

    # Convergence metadata
    iterations::Int
    converged::Bool
    tolerance::Float64

    # Stored estimation-sample vectors (for predict())
    sample::Vector{Int}
    y::Vector{Float64}
    X::Matrix{Float64}
    true_w::Vector{Float64}
    resid::Vector{Float64}
    xb::Vector{Float64}
    d::Union{Nothing, Vector{Float64}}
    fes::Union{Nothing, Dict{String, Matrix{Float64}}}
    hdfe_state::HDFEObject
end

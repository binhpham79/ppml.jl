module PPML

using LinearAlgebra
using Printf
using Statistics
using Random
using DataFrames
using StatsModels

export AbsorbTerm, DoFRow, PPMLResult, RegHDFEResult, BiasResult
export ETWFECell, ETWFEResult, ETWFEAggRow, ETWFEAgg
export LincomResult, WaldResult, EstStore, RegTable
export ppmlhdfe, reghdfe, ppml_fe_bias, etwfe_ppml, aggregate, to_dataframe
export predict, print_results, print_bias_results, fe, ppml
export lincom, wald_test, eststo!, estclear!, esttab, esttab_panels

include("types.jl")
include("utils.jl")
include("hdfe.jl")
include("separation_simplex.jl")
include("separation_relu.jl")
include("vce.jl")
include("irls.jl")
include("reghdfe.jl")
include("postestimation.jl")
include("fe_bias.jl")
include("formatting.jl")
include("lincom.jl")
include("dataframe_api.jl")
include("etwfe.jl")
include("report.jl")
include("esttab.jl")
include("esttab_backends.jl")

# Backward-compatible wrapper matching the original ppml(y, X, fe_columns; cluster=nothing, ...)
function ppml(y, X, fe_columns; cluster = nothing, tol = 1e-8, maxit = 200, verbose = false)
    terms = [AbsorbTerm(collect(f); name = "fe$i") for (i, f) in enumerate(fe_columns)]
    r = ppmlhdfe(y, X, terms;
                 cluster = cluster,
                 tolerance = tol,
                 maxiter = maxit,
                 verbose = verbose ? 1 : -1)
    k = length(r.coef) - 1
    (coef = r.coef[1:k], se = r.se[1:k], vcov = r.vcov[1:k, 1:k],
     cons = r.cons, se_cons = r.se_cons,
     nobs = Int(round(r.nobs)),
     dropped = r.num_singletons + r.num_separated,
     deviance = r.deviance, ll = r.ll, r2_p = r.r2_p,
     chi2 = r.chi2, nclust = r.n_clust,
     df_resid = Int(round(r.df_resid)),
     dof = [(cats = d.categories, redundant = d.redundant, coefs = d.coefs, nested = d.nested) for d in r.dof],
     iterations = r.iterations, converged = r.converged)
end

end # module PPML

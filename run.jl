# Usage:  julia --project=. -t auto run.jl test_data.csv
# Edit the settings below to match your variables, or pass options cleanly in code.
using Pkg
Pkg.activate(@__DIR__; io = devnull)
using CSV, DataFrames, ReadStatTables, Printf
include(joinpath(@__DIR__, "src", "PPML.jl"))
using .PPML

const Y       = :y
const XVARS   = [:x1, :x2, :x3]
const ABSORB  = "et it pair"        # Stata-style absorb() string (supports #, ##c., etc.)
const CLUSTER = :pair               # Symbol, Tuple/Vector of Symbols (multi-way), or nothing

path = length(ARGS) >= 1 ? ARGS[1] : error("Usage: julia --project=. -t auto run.jl <data.csv|data.dta>")
t_start = time()
df = endswith(lowercase(path), ".dta") ? DataFrame(readstat(path)) : CSV.read(path, DataFrame)
t_load = time() - t_start

# Warm-up on a tiny fake sample so compile time is separated from estimation time
let n = 500
    wdf = DataFrame(
        y = rand(n) .+ 1.0,
        x1 = randn(n), x2 = randn(n), x3 = randn(n),
        et = rand(1:10, n), it = rand(1:10, n), pair = rand(1:20, n)
    )
    ppmlhdfe(wdf, :y, [:x1, :x2, :x3]; absorb = "et it pair", cluster = :pair, verbose = -1)
end

t_est = @elapsed res = ppmlhdfe(df, Y, XVARS; absorb = ABSORB, cluster = CLUSTER, d = true)

print_results(res)
@printf("\nEstimation time : %10.2f s\n", t_est)
@printf("Data loading    : %10.2f s\n", t_load)
@printf("Total (with compile): %6.2f s\n", time() - t_start)

out = DataFrame(
    variable = res.varnames,
    coef = res.coef,
    se = res.se,
    z = [res.omitted[i] || res.se[i] == 0 ? NaN : res.coef[i] / res.se[i] for i in eachindex(res.coef)],
    omitted = res.omitted,
)
out.estimation_time_s .= round(t_est, digits = 3)
CSV.write("ppml_results.csv", out)

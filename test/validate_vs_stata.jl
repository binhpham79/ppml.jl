# Automated 1-to-1 numerical validation against Stata 19 (ppmlhdfe v2.3.3 & ppml_fe_bias v1.1)
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)
using CSV, DataFrames, StatsModels, Printf, Random, LinearAlgebra
include(joinpath(@__DIR__, "..", "src", "PPML.jl"))
using .PPML

const STATA_EXE = raw"C:\Program Files\Stata19\StataBE-64.exe"
const WORKDIR = mktempdir()
println("Validation scratch dir: $WORKDIR")

# ------------------------------------------------------------------
# Helper: run a Stata .do script in batch mode and load exported CSV
# ------------------------------------------------------------------
function run_stata_do(name::String, code::String)
    do_path = joinpath(WORKDIR, "$(name).do")
    log_path = joinpath(WORKDIR, "$(name).log")
    write(do_path, code)
    # Stata batch mode: /e do "<file>"
    run(Cmd(`$STATA_EXE /e do $do_path`; dir = WORKDIR))
    if !isfile(log_path)
        error("Stata did not produce log for $name")
    end
    log_txt = read(log_path, String)
    if occursin(r"\br\(\d+\);"m, log_txt)
        println("=== STATA LOG ($name) ===")
        println(log_txt)
        error("Stata returned an error in scenario $name")
    end
    return log_txt
end

failures = 0
function check_close(label, jl_val, st_val; tol = 1e-8)
    global failures
    err = abs(jl_val - st_val) / max(1.0, abs(st_val))
    ok = isfinite(err) && err <= tol
    if !ok
        failures += 1
        @printf("  [FAIL] %-34s  Julia=%18.10g  Stata=%18.10g  relerr=%.3e\n", label, jl_val, st_val, err)
    else
        @printf("  [PASS] %-34s  Julia=%18.10g  Stata=%18.10g  relerr=%.3e\n", label, jl_val, st_val, err)
    end
end

function check_eq(label, jl_val, st_val)
    global failures
    ok = jl_val == st_val
    if !ok
        failures += 1
        println("  [FAIL] $label  Julia=$jl_val  Stata=$st_val")
    else
        println("  [PASS] $label  Julia=$jl_val  Stata=$st_val")
    end
end

function read_scalars(csv_path::String)
    d = Dict{String, Float64}()
    df = CSV.read(csv_path, DataFrame)
    for row in eachrow(df)
        v = row.val
        d[String(row.key)] = v isa Real ? Float64(v) :
                             (s = strip(String(v)); s == "." || isempty(s) ? NaN : parse(Float64, s))
    end
    return d
end

function compare_ppml(name::String, res::PPMLResult, prefix::String; tol = 1e-7)
    println("\n--- Scenario: $name ---")
    sc = read_scalars(joinpath(WORKDIR, "$(prefix)_scalars.csv"))
    cf = CSV.read(joinpath(WORKDIR, "$(prefix)_coef.csv"), DataFrame)

    check_eq("N", Int(round(res.nobs)), Int(round(sc["N"])))
    check_close("df_resid", res.df_resid, sc["df"], tol = 1e-12)
    check_close("deviance", res.deviance, sc["deviance"], tol = tol)
    check_close("ll", res.ll, sc["ll"], tol = tol)
    check_close("ll_0", res.ll_0, sc["ll_0"], tol = tol)
    check_close("r2_p", res.r2_p, sc["r2_p"], tol = tol)
    if haskey(sc, "chi2") && isfinite(sc["chi2"])
        check_close("chi2", res.chi2, sc["chi2"], tol = tol)
    end
    if haskey(sc, "N_clust") && isfinite(sc["N_clust"]) && res.n_clust !== nothing
        check_eq("N_clust", res.n_clust, Int(round(sc["N_clust"])))
    end
    if haskey(sc, "num_singletons") && isfinite(sc["num_singletons"])
        check_eq("num_singletons", res.num_singletons, Int(round(sc["num_singletons"])))
    end
    if haskey(sc, "num_separated") && isfinite(sc["num_separated"])
        check_eq("num_separated", res.num_separated, Int(round(sc["num_separated"])))
    end
    if haskey(sc, "df_a") && isfinite(sc["df_a"])
        check_eq("df_a", res.df_a, Int(round(sc["df_a"])))
    end
    for i in 1:nrow(cf)
        vname = String(cf.var[i])
        st_b = Float64(cf.b[i])
        st_se = Float64(cf.se[i])
        # Match by name
        jl_idx = findfirst(==(vname), res.varnames)
        if jl_idx === nothing
            global failures += 1
            println("  [FAIL] missing var $vname in Julia result")
            continue
        end
        check_close("b[$vname]", res.coef[jl_idx], st_b, tol = tol)
        check_close("se[$vname]", res.se[jl_idx], st_se, tol = tol)
    end
end

function compare_bias(name::String, br::BiasResult, prefix::String; tol = 1e-7)
    println("\n--- Scenario: $name ---")
    df = CSV.read(joinpath(WORKDIR, "$(prefix).csv"), DataFrame)
    for i in 1:nrow(df)
        v = String(df.var[i])
        check_close("orig_se[$v]", br.orig_se[i], Float64(df.orig_se[i]), tol = tol)
        if br.se !== nothing && hasproperty(df, :adj_se)
            check_close("adj_se[$v]", br.se[i], Float64(df.adj_se[i]), tol = tol)
        end
        if !br.twoway && hasproperty(df, :bias)
            check_close("bias[$v]", br.bias[i], Float64(df.bias[i]), tol = tol)
        end
    end
end

# ------------------------------------------------------------------
# Helper Stata matrix/scalar exporter snippet
# ------------------------------------------------------------------
stata_export_ppml(prefix::String) = """
tempname fh
file open `fh' using "$(prefix)_scalars.csv", write replace
file write `fh' "key,val" _n
file write `fh' "N," %21.15g (e(N)) _n
file write `fh' "df," %21.15g (e(df)) _n
file write `fh' "deviance," %21.15g (e(deviance)) _n
file write `fh' "ll," %21.15g (e(ll)) _n
file write `fh' "ll_0," %21.15g (e(ll_0)) _n
file write `fh' "r2_p," %21.15g (e(r2_p)) _n
file write `fh' "chi2," %21.15g (e(chi2)) _n
file write `fh' "N_clust," %21.15g (e(N_clust)) _n
file write `fh' "num_singletons," %21.15g (e(num_singletons)) _n
file write `fh' "num_separated," %21.15g (e(num_separated)) _n
file write `fh' "df_a," %21.15g (e(df_a)) _n
file close `fh'

file open `fh' using "$(prefix)_coef.csv", write replace
file write `fh' "var,b,se" _n
local names : colnames e(b)
tempname bb VV
matrix `bb' = e(b)
matrix `VV' = e(V)
local nc = colsof(`bb')
forvalues k = 1/`nc' {
    local nm : word `k' of `names'
    local nm = subinstr("`nm'", "o.", "", 1)
    file write `fh' "`nm'," %21.15g (`bb'[1,`k']) "," %21.15g (sqrt(`VV'[`k',`k'])) _n
}
file close `fh'
"""

# ------------------------------------------------------------------
# 1. Baseline 3-way test_data.csv (clustered + predict)
# ------------------------------------------------------------------
test_csv = joinpath(@__DIR__, "..", "test_data.csv")
run_stata_do("s1_baseline", """
clear all
import delimited "`=subinstr("$(replace(test_csv, "\\" => "/"))", "\\", "/", .)'", clear
ppmlhdfe y x1 x2 x3, absorb(et it pair) vce(cluster pair) tol(1e-10) d
$(stata_export_ppml("s1"))
predict double mu_st, mu
predict double eta_st, eta
predict double xb_st, xb
predict double d_st, d
predict double dev_st, deviance
predict double resp_st, response
predict double pears_st, pearson
predict double ansc_st, anscombe
predict double work_st, working
keep mu_st eta_st xb_st d_st dev_st resp_st pears_st ansc_st work_st
export delimited using "s1_pred.csv", replace

// Also test robust (unclustered)
import delimited "$(replace(test_csv, "\\" => "/"))", clear
ppmlhdfe y x1 x2 x3, absorb(et it pair) vce(robust) tol(1e-10)
$(stata_export_ppml("s1_rob"))

// Also test noabsorb
ppmlhdfe y x1 x2 x3, tol(1e-10)
$(stata_export_ppml("s1_noabs"))

// Also test k=0 (FE only)
ppmlhdfe y, absorb(et it pair) tol(1e-10)
$(stata_export_ppml("s1_k0"))

// Also test collinear variable
gen double x_dup = x1 + 2 * x2
ppmlhdfe y x1 x2 x_dup x3, absorb(et it pair) vce(cluster pair) tol(1e-10)
$(stata_export_ppml("s1_coll"))
""")

df1 = CSV.read(test_csv, DataFrame)
r1 = ppmlhdfe(df1, :y, [:x1, :x2, :x3]; absorb = "et it pair", cluster = :pair, tolerance = 1e-10, d = true, verbose = -1)
compare_ppml("1a. test_data.csv 3-way cluster", r1, "s1"; tol = 1e-7)

# Compare predictions (at tol=1e-10 deviance, individual eta/d differ by O(sqrt(tol)) ~ 1e-5; verify relative error cleanly)
p1 = CSV.read(joinpath(WORKDIR, "s1_pred.csv"), DataFrame)
check_close("predict(:mu) maxerr", maximum(abs.(predict(r1, :mu) .- p1.mu_st)), 0.0, tol = 1e-4)
check_close("predict(:eta) maxerr", maximum(abs.(predict(r1, :eta) .- p1.eta_st)), 0.0, tol = 5e-4)
check_close("predict(:xb) maxerr", maximum(abs.(predict(r1, :xb) .- p1.xb_st)), 0.0, tol = 1e-6)
check_close("predict(:d) maxerr", maximum(abs.(predict(r1, :d) .- p1.d_st)), 0.0, tol = 5e-4)
check_close("predict(:deviance) maxerr", maximum(abs.(predict(r1, :deviance) .- p1.dev_st)), 0.0, tol = 1e-4)
check_close("predict(:response) maxerr", maximum(abs.(predict(r1, :response) .- p1.resp_st)), 0.0, tol = 1e-4)
check_close("predict(:pearson) maxerr", maximum(abs.(predict(r1, :pearson) .- p1.pears_st)), 0.0, tol = 5e-4)
check_close("predict(:anscombe) maxerr", maximum(abs.(predict(r1, :anscombe) .- p1.ansc_st)), 0.0, tol = 1e-4)
check_close("predict(:working) maxerr", maximum(abs.(predict(r1, :working) .- p1.work_st)), 0.0, tol = 5e-3)

r1_rob = ppmlhdfe(df1, :y, [:x1, :x2, :x3]; absorb = "et it pair", tolerance = 1e-10, verbose = -1)
compare_ppml("1b. test_data.csv 3-way robust", r1_rob, "s1_rob"; tol = 1e-7)

r1_noabs = ppmlhdfe(df1, :y, [:x1, :x2, :x3]; absorb = nothing, tolerance = 1e-10, verbose = -1)
compare_ppml("1c. test_data.csv noabsorb", r1_noabs, "s1_noabs"; tol = 1e-7)

r1_k0 = ppmlhdfe(df1, :y, Symbol[]; absorb = "et it pair", tolerance = 1e-10, verbose = -1)
compare_ppml("1d. test_data.csv k=0 (FE only)", r1_k0, "s1_k0"; tol = 1e-7)

df1_c = copy(df1)
df1_c.x_dup = df1_c.x1 .+ 2.0 .* df1_c.x2
r1_coll = ppmlhdfe(df1_c, :y, [:x1, :x2, :x_dup, :x3]; absorb = "et it pair", cluster = :pair, tolerance = 1e-10, verbose = -1)
compare_ppml("1e. test_data.csv collinear", r1_coll, "s1_coll"; tol = 1e-7)

# ------------------------------------------------------------------
# 2. Gravity panel with zeros: 3-way exact & approx, 2-way,
#    multi-way cluster, weights, offset/exposure, absorbed slopes
# ------------------------------------------------------------------
rng = MersenneTwister(2025)
ni, nj, T = 12, 12, 4
rows = [(i, j, t) for i in 1:ni for j in 1:nj for t in 1:T if i != j]
i_v = [r[1] for r in rows]
j_v = [r[2] for r in rows]
t_v = [r[3] for r in rows]
n = length(rows)
x1 = randn(rng, n)
x2 = randn(rng, n)
off = 0.2 .* randn(rng, n)
expos = exp.(off)
pw = 0.5 .+ 2.0 .* rand(rng, n)
fw = Float64.(rand(rng, 1:4, n))
eta_true = 0.5 .* x1 .- 0.3 .* x2 .+ 0.2 .* sin.(i_v .+ 0.5 .* t_v) .+ 0.2 .* cos.(j_v .- 0.5 .* t_v) .+ 0.1 .* sin.(i_v .* j_v)
y = Float64.(floor.(exp.(eta_true) .* (rand(rng, n) .< 0.85) .* (0.3 .+ 1.8 .* rand(rng, n))))
# Drop ~5% rows to make panel unbalanced!
keep_unb = rand(rng, n) .> 0.05
df2 = DataFrame(y = y, x1 = x1, x2 = x2, i = i_v, j = j_v, t = t_v,
                off = off, expos = expos, pw = pw, fw = fw)[keep_unb, :]
df2_csv = joinpath(WORKDIR, "grav2.csv")
CSV.write(df2_csv, df2)

run_stata_do("s2_gravity", """
clear all
import delimited "$(replace(df2_csv, "\\" => "/"))", clear

// 2a. 3-way ppmlhdfe + ppml_fe_bias exact & approx
ppmlhdfe y x1 x2, absorb(i#t j#t i#j) vce(cluster i#j) tol(1e-12) d
$(stata_export_ppml("s2_3w"))
predict double lam3, mu
matrix b3 = e(b)

preserve
ppml_fe_bias y x1 x2, i(i) j(j) t(t) lambda(lam3) beta(b3) exact notable
matrix bias_ex = r(bias)
restore

ppml_fe_bias y x1 x2, i(i) j(j) t(t) lambda(lam3) beta(b3) exact bias(b_ex) v(v_ex) notable
matrix v_orig = J(2, 2, 0)
tempname fh
file open `fh' using "s2_bias_ex.csv", write replace
file write `fh' "var,bias,adj_se" _n
file write `fh' "x1," %21.15g (b_ex[1,1]) "," %21.15g (sqrt(v_ex[1,1])) _n
file write `fh' "x2," %21.15g (b_ex[2,1]) "," %21.15g (sqrt(v_ex[2,2])) _n
file close `fh'

ppml_fe_bias y x1 x2, i(i) j(j) t(t) lambda(lam3) beta(b3) approx bias(b_ap) v(v_ap) notable
file open `fh' using "s2_bias_ap.csv", write replace
file write `fh' "var,bias,adj_se" _n
file write `fh' "x1," %21.15g (b_ap[1,1]) "," %21.15g (sqrt(v_ap[1,1])) _n
file write `fh' "x2," %21.15g (b_ap[2,1]) "," %21.15g (sqrt(v_ap[2,2])) _n
file close `fh'

// 2b. 2-way ppmlhdfe + ppml_fe_bias twoway
ppmlhdfe y x1 x2, absorb(i#t j#t) vce(cluster i#j) tol(1e-10) d
$(stata_export_ppml("s2_2w"))
predict double lam2, mu
matrix b2 = e(b)
ppml_fe_bias y x1 x2, i(i) j(j) t(t) lambda(lam2) beta(b2) twoway v(v_2w) notable
file open `fh' using "s2_bias_2w.csv", write replace
file write `fh' "var,adj_se" _n
file write `fh' "x1," %21.15g (sqrt(v_2w[1,1])) _n
file write `fh' "x2," %21.15g (sqrt(v_2w[2,2])) _n
file close `fh'

// 2c. Multi-way clustering (2-way cluster i j)
ppmlhdfe y x1 x2, absorb(i j t) vce(cluster i j) tol(1e-10)
$(stata_export_ppml("s2_mcl"))

// 2d. Weights: pweight and fweight
ppmlhdfe y x1 x2 [pw=pw], absorb(i#t j#t) vce(cluster i#j) tol(1e-10)
$(stata_export_ppml("s2_pw"))

ppmlhdfe y x1 x2 [fw=fw], absorb(i#t j#t) vce(robust) tol(1e-10)
$(stata_export_ppml("s2_fw"))

// 2e. Offset & exposure
ppmlhdfe y x1 x2, absorb(i#t j#t) offset(off) vce(cluster i#j) tol(1e-10)
$(stata_export_ppml("s2_off"))

ppmlhdfe y x1 x2, absorb(i#t j#t) exposure(expos) vce(cluster i#j) tol(1e-10)
$(stata_export_ppml("s2_exp"))

// 2f. Absorbed slopes (i.i##c.t and i.i#c.t)
ppmlhdfe y x1 x2, absorb(i##c.t j) vce(cluster i) tol(1e-10)
$(stata_export_ppml("s2_slp1"))

ppmlhdfe y x1 x2, absorb(i j i#c.t) vce(cluster i) tol(1e-10)
$(stata_export_ppml("s2_slp2"))
""")

# Compare 2a: 3-way gravity + exact & approx bias
r2_3w = ppmlhdfe(df2, :y, [:x1, :x2]; absorb = "i#t j#t i#j", cluster = "i#j", tolerance = 1e-12, d = true, verbose = -1)
compare_ppml("2a. Unbalanced 3-way gravity", r2_3w, "s2_3w"; tol = 1e-6)

b_ex = ppml_fe_bias(df2, r2_3w; i = :i, j = :j, t = :t, exact = true)
println("\n--- Scenario: 2a-bias-exact ---")
st_ex = CSV.read(joinpath(WORKDIR, "s2_bias_ex.csv"), DataFrame)
for (k, v) in enumerate(["x1", "x2"])
    check_close("bias_exact[$v]", b_ex.bias[k], st_ex.bias[k], tol = 1e-5)
    check_close("adj_se_exact[$v]", b_ex.se[k], st_ex.adj_se[k], tol = 1e-5)
end

b_ap = ppml_fe_bias(df2, r2_3w; i = :i, j = :j, t = :t, approx = true)
println("\n--- Scenario: 2a-bias-approx ---")
st_ap = CSV.read(joinpath(WORKDIR, "s2_bias_ap.csv"), DataFrame)
for (k, v) in enumerate(["x1", "x2"])
    check_close("bias_approx[$v]", b_ap.bias[k], st_ap.bias[k], tol = 1e-5)
    check_close("adj_se_approx[$v]", b_ap.se[k], st_ap.adj_se[k], tol = 1e-5)
end

# Compare 2b: 2-way gravity + twoway SE correction
r2_2w = ppmlhdfe(df2, :y, [:x1, :x2]; absorb = "i#t j#t", cluster = "i#j", tolerance = 1e-10, d = true, verbose = -1)
compare_ppml("2b. Unbalanced 2-way gravity", r2_2w, "s2_2w"; tol = 1e-6)

b_2w = ppml_fe_bias(df2, r2_2w; i = :i, j = :j, t = :t, twoway = true)
println("\n--- Scenario: 2b-bias-twoway ---")
st_2w = CSV.read(joinpath(WORKDIR, "s2_bias_2w.csv"), DataFrame)
for (k, v) in enumerate(["x1", "x2"])
    check_close("adj_se_twoway[$v]", b_2w.se[k], st_2w.adj_se[k], tol = 1e-5)
end

# Compare 2c: multi-way clustering
r2_mcl = ppmlhdfe(df2, :y, [:x1, :x2]; absorb = "i j t", cluster = [:i, :j], tolerance = 1e-10, verbose = -1)
compare_ppml("2c. Multi-way cluster (i j)", r2_mcl, "s2_mcl"; tol = 1e-6)

# Compare 2d: weights
r2_pw = ppmlhdfe(df2, :y, [:x1, :x2]; absorb = "i#t j#t", cluster = "i#j", weights = :pw, weight_type = :pweight, tolerance = 1e-10, verbose = -1)
compare_ppml("2d-1. pweight", r2_pw, "s2_pw"; tol = 1e-6)

r2_fw = ppmlhdfe(df2, :y, [:x1, :x2]; absorb = "i#t j#t", weights = :fw, weight_type = :fweight, tolerance = 1e-10, verbose = -1)
compare_ppml("2d-2. fweight", r2_fw, "s2_fw"; tol = 1e-6)

# Compare 2e: offset & exposure
r2_off = ppmlhdfe(df2, :y, [:x1, :x2]; absorb = "i#t j#t", offset = :off, cluster = "i#j", tolerance = 1e-10, verbose = -1)
compare_ppml("2e-1. offset", r2_off, "s2_off"; tol = 1e-6)

r2_exp = ppmlhdfe(df2, :y, [:x1, :x2]; absorb = "i#t j#t", exposure = :expos, cluster = "i#j", tolerance = 1e-10, verbose = -1)
compare_ppml("2e-2. exposure", r2_exp, "s2_exp"; tol = 1e-6)

# Compare 2f: absorbed slopes
r2_s1 = ppmlhdfe(df2, :y, [:x1, :x2]; absorb = "i##c.t j", cluster = :i, tolerance = 1e-10, verbose = -1)
compare_ppml("2f-1. absorbed slopes (i##c.t j)", r2_s1, "s2_slp1"; tol = 1e-6)

r2_s2 = ppmlhdfe(df2, :y, [:x1, :x2]; absorb = "i j i#c.t", cluster = :i, tolerance = 1e-10, verbose = -1)
compare_ppml("2f-2. absorbed slopes (i j i#c.t)", r2_s2, "s2_slp2"; tol = 1e-6)

# ------------------------------------------------------------------
# 3. Complete separation scenario (fe + simplex + relu)
# ------------------------------------------------------------------
rng3 = MersenneTwister(99)
n3 = 300
g1 = repeat(1:15, inner = 20)
g2 = repeat(1:20, outer = 15)
x1_3 = randn(rng3, n3)
x2_3 = randn(rng3, n3)
y3 = Float64.(floor.(exp.(0.4 .* x1_3 .- 0.2 .* x2_3) .* (0.5 .+ rand(rng3, n3)) .* (rand(rng3, n3) .< 0.8)))
y3[g1 .== 1] .= 0.0 # FE separation
sep_d = zeros(n3)
zpos = findall(i -> y3[i] == 0.0 && g1[i] > 1, 1:n3)[1:4]
sep_d[zpos] .= 1.0  # Simplex separation
df3 = DataFrame(y = y3, x1 = x1_3, x2 = x2_3, sep_d = sep_d, g1 = g1, g2 = g2)
df3_csv = joinpath(WORKDIR, "sep3.csv")
CSV.write(df3_csv, df3)

run_stata_do("s3_sep", """
clear all
import delimited "$(replace(df3_csv, "\\" => "/"))", clear
ppmlhdfe y x1 x2 sep_d, absorb(g1 g2) vce(cluster g1) tol(1e-10)
$(stata_export_ppml("s3_sep"))
""")

r3 = ppmlhdfe(df3, :y, [:x1, :x2, :sep_d]; absorb = "g1 g2", cluster = :g1, tolerance = 1e-10, verbose = -1)
compare_ppml("3. Separation (fe + simplex + relu)", r3, "s3_sep"; tol = 1e-6)

println("\n=======================================================")
if failures == 0
    println("ALL STATA VALIDATION CHECKS PASSED!")
else
    println("TOTAL FAILURES: $failures")
    exit(1)
end

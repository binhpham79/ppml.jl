using Test
using Random
using LinearAlgebra
using Statistics
using DataFrames
using StatsModels
using PPML

@testset "Native reghdfe & API polish" begin
    rng = MersenneTwister(20270101)
    n_i, n_j, n_t = 12, 12, 6
    rows = NamedTuple[]
    a_i = randn(rng, n_i)
    a_j = randn(rng, n_j)
    a_t = randn(rng, n_t)
    slope_i = 0.25 .* randn(rng, n_i)
    for i in 1:n_i, j in 1:n_j, t in 1:n_t
        i == j && continue
        x1 = randn(rng)
        x2 = 0.3 * x1 + randn(rng)
        x3 = randn(rng)
        w = 0.5 + 2.0 * rand(rng)
        fw = rand(rng, 1:4)
        et = "$(i)_$(t)"
        it = "$(j)_$(t)"
        pair = "$(i)_$(j)"
        y = 1.5 + 0.8 * x1 - 0.5 * x2 + 0.3 * x3 + a_i[i] + a_j[j] + a_t[t] + slope_i[i] * t + 0.6 * randn(rng)
        y_count = max(0.0, exp(0.2 + 0.4 * x1 - 0.2 * x2 + 0.1 * a_i[i] + 0.1 * a_j[j]) * (rand(rng) < 0.15 ? 0.0 : 1.0))
        push!(rows, (i = i, j = j, t = t, et = et, it = it, pair = pair,
                     x1 = x1, x2 = x2, x3 = x3, x_dup = x1 + 0.5 * x2,
                     w = w, fw = fw, y = y, y_count = y_count, tf = Float64(t)))
    end
    df = DataFrame(rows)
    # Append one singleton observation in a new exporter-time and importer-time
    push!(df, (i = 99, j = 99, t = 99, et = "99_99", it = "99_99", pair = "99_99",
               x1 = 0.1, x2 = -0.2, x3 = 0.3, x_dup = 0.0,
               w = 1.0, fw = 1, y = 2.0, y_count = 1.0, tf = 99.0))

    @testset "Unadjusted, robust, 1-way & 2-way cluster" begin
        r_ols = reghdfe(df, :y, [:x1, :x2, :x3]; absorb = [:et, :it], vce = :unadjusted)
        r_rob = reghdfe(df, :y, [:x1, :x2, :x3]; absorb = [:et, :it], vce = :robust)
        r_cl1 = reghdfe(df, :y, [:x1, :x2, :x3]; absorb = [:et, :it], cluster = :pair)
        r_cl2 = reghdfe(df, :y, [:x1, :x2, :x3]; absorb = [:et, :it], cluster = (:i, :j))

        @test r_ols isa RegHDFEResult
        @test r_ols.vcetype == :unadjusted
        @test r_rob.vcetype == :robust
        @test r_cl1.vcetype == :cluster
        @test r_cl2.vcetype == :cluster && r_cl2.n_clustervars == 2
        @test r_ols.num_singletons == 1
        @test r_ols.coef ≈ r_rob.coef atol = 1e-12
        @test r_ols.coef ≈ r_cl1.coef atol = 1e-12
        @test r_ols.coef ≈ r_cl2.coef atol = 1e-12
        @test r_ols.r2 > 0.5 && r_ols.r2_within > 0.5
        @test isfinite(r_ols.F) && isfinite(r_rob.F) && isfinite(r_cl1.F)
        @test r_cl1.df_resid == min(r_cl1.nobs - r_cl1.df_a - r_cl1.df_m, r_cl1.n_clust - 1)
    end

    @testset "Nested FE, weights, collinearity, noabsorb, slopes" begin
        r_nest = reghdfe(df, :y, [:x1, :x2, :x3]; absorb = [:et, :it, :pair], cluster = :pair)
        @test r_nest.df_a_nested > 0
        @test any(d.nested for d in r_nest.dof)

        r_aw = reghdfe(df, :y, [:x1, :x2]; absorb = [:et, :it], weights = :w, weight_type = :aweight, vce = :robust)
        r_pw = reghdfe(df, :y, [:x1, :x2]; absorb = [:et, :it], weights = :w, weight_type = :pweight)
        @test r_pw.vcetype == :robust # auto-upgraded
        @test r_aw.coef ≈ r_pw.coef atol = 1e-12
        @test r_aw.se ≈ r_pw.se atol = 1e-12

        r_fw = reghdfe(df, :y, [:x1, :x2]; absorb = [:et, :it], weights = :fw, weight_type = :fweight)
        @test r_fw.nobs == sum(df.fw[r_fw.sample])

        r_col = reghdfe(df, :y, [:x1, :x2, :x_dup]; absorb = [:et, :it])
        @test count(r_col.omitted) == 1
        @test r_col.rank == 2

        r_noabs = reghdfe(df, :y, [:x1, :x2]; cluster = :pair)
        @test r_noabs.noabsorb
        @test r_noabs.df_a == 1
        @test r_noabs.has_intercept

        r_slope = reghdfe(df, :y, [:x1, :x2]; absorb = "i#t j#t i##c.tf", cluster = :pair)
        @test r_slope.converged && isfinite(r_slope.r2)
        @test r_slope.has_intercept

        r_pure_slope = reghdfe(df, :y, [:x1, :x2]; absorb = "i.i#c.tf", vce = :robust)
        @test !r_pure_slope.has_intercept
        @test length(r_pure_slope.varnames) == 2
    end

    @testset "@formula, d/savefe, predict, lincom(label), wald_test, report" begin
        r_str = reghdfe(df, :y, [:x1, :x2]; absorb = "i#t j#t", cluster = :pair, d = true, savefe = true)
        r_frm = reghdfe(df, @formula(y ~ x1 + x2 + fe(et) + fe(it)); cluster = :pair)
        @test r_str.coef ≈ r_frm.coef atol = 1e-10
        @test r_str.se ≈ r_frm.se atol = 1e-10

        @test predict(r_str, :xbd) ≈ r_str.y .- r_str.resid atol = 1e-12
        @test predict(r_str, :residuals) ≈ r_str.resid atol = 1e-12
        @test predict(r_str, :xb) .+ predict(r_str, :d) .+ predict(r_str, :residuals) ≈ r_str.y atol = 1e-10
        @test length(predict(r_str, :stdp)) == r_str.n_rows
        @test r_str.fes !== nothing && length(r_str.fes) == 2

        # String-form lincom now accepts label keyword and uses Student-t for RegHDFEResult
        lc = lincom(r_str, "x1 + x2"; label = "Sum x1+x2")
        @test lc.expr == "Sum x1+x2"
        @test isfinite(lc.df) && lc.df == r_str.df_resid
        @test occursin("t = ", sprint(show, lc))

        wt = wald_test(r_str, [:x1, :x2])
        @test wt.df == 2 && isfinite(wt.fstat) && isfinite(wt.df_resid)
        @test occursin("F(2,", sprint(show, wt))
        @test wt.fstat ≈ r_str.F rtol = 1e-8

        io = IOBuffer()
        print_results(r_str; io = io)
        out = String(take!(io))
        @test occursin("HDFE Linear regression", out)
        @test occursin("Within R-sq.", out)
        @test occursin("P>|t|", out)
    end

    @testset "esttab integration & unweighted ppml_fe_bias warning" begin
        r_lin = reghdfe(df, :y, [:x1, :x2]; absorb = [:et, :it], cluster = :pair)
        r_ppml = ppmlhdfe(df, :y_count, [:x1, :x2]; absorb = [:et, :it], cluster = :pair)
        r_ppml_w = ppmlhdfe(df, :y_count, [:x1, :x2]; absorb = [:et, :it], weights = :w, weight_type = :pweight)

        store = EstStore()
        eststo!(store, r_lin; name = "OLS")
        eststo!(store, r_ppml; name = "PPML")
        io = IOBuffer()
        tbl = esttab(store;
                     stats = [:N, :N_clust, :r2, :ar2, :r2_within, :rmse, :F, :r2_p],
                     starlevels = ["*" => 0.10, "**" => 0.05, "***" => 0.01],
                     io = io)
        txt = String(take!(io))
        @test occursin("R-sq", txt) && occursin("adj. R-sq", txt)
        @test occursin("within R-sq", txt) && occursin("rmse", txt)
        @test occursin("pseudo R-sq", txt)

        # ppml_fe_bias on weighted PPMLResult emits warning
        @test_logs (:warn, r"unweighted") ppml_fe_bias(df, r_ppml_w; i = :i, j = :j, t = :t, twoway = true)
    end
end

# Unit tests for PPML module (no Stata required)
using Test
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)
using DataFrames, StatsModels, CSV, Random, LinearAlgebra
include(joinpath(@__DIR__, "..", "src", "PPML.jl"))
using .PPML

@testset "PPML Unit & API Tests" begin
    df = CSV.read(joinpath(@__DIR__, "..", "test_data.csv"), DataFrame)

    @testset "DataFrame API vs @formula API vs legacy ppml()" begin
        r1 = ppmlhdfe(df, :y, [:x1, :x2, :x3]; absorb = "et it pair", cluster = :pair, d = true, savefe = true, verbose = -1)
        r2 = ppmlhdfe(df, @formula(y ~ x1 + x2 + x3 + fe(et) + fe(it) + fe(pair)); cluster = :pair, verbose = -1)
        r3 = ppmlhdfe(df, @formula(y ~ x1 + x2 + x3); absorb = [:et, :it, :pair], cluster = :pair, verbose = -1)
        r4 = ppml(df.y, Matrix(df[:, [:x1, :x2, :x3]]), (df.et, df.it, df.pair); cluster = df.pair)

        @test r1.converged && r2.converged && r3.converged && r4.converged
        @test r1.coef ≈ r2.coef atol = 1e-10
        @test r1.se   ≈ r2.se   atol = 1e-10
        @test r1.coef ≈ r3.coef atol = 1e-10
        @test r1.coef[1:3] ≈ r4.coef atol = 1e-10
        @test r1.cons ≈ r4.cons atol = 1e-10
        @test r1.fes !== nothing && haskey(r1.fes, "et") && haskey(r1.fes, "it") && haskey(r1.fes, "pair")
        @test r1.d !== nothing && length(r1.d) == r1.n_rows

        # Reconstructed sum of FEs equals d
        fe_sum = r1.fes["et"][:, 1] .+ r1.fes["it"][:, 1] .+ r1.fes["pair"][:, 1]
        fe_sum .-= sum(r1.mu .* fe_sum) / sum(r1.mu)
        @test fe_sum ≈ r1.d atol = 1e-5

        # All 11 predict modes work and are self-consistent
        mu = predict(r1, :mu)
        eta = predict(r1, :eta)
        xbd = predict(r1, :xbd)
        xb = predict(r1, :xb)
        d = predict(r1, :d)
        stdp = predict(r1, :stdp)
        @test eta ≈ xbd
        @test eta ≈ xb .+ d
        @test mu ≈ exp.(eta)
        @test all(isfinite, stdp) && all(>=(0), stdp)
        @test predict(r1, :response) ≈ r1.y .- mu
        @test predict(r1, :scores)   ≈ r1.y .- mu
        @test predict(r1, :pearson)  ≈ (r1.y .- mu) ./ sqrt.(mu)
        @test predict(r1, :working)  ≈ (r1.y .- mu) ./ mu
        @test length(predict(r1, :deviance)) == r1.n_rows
        @test length(predict(r1, :anscombe)) == r1.n_rows
    end

    @testset "Collinearity detection" begin
        dfc = copy(df)
        dfc.x_dup = dfc.x1 .+ 2.0 .* dfc.x2
        rc = ppmlhdfe(dfc, :y, [:x1, :x2, :x_dup, :x3]; absorb = "et it pair", cluster = :pair, verbose = -1)
        @test rc.omitted[3] == true
        @test rc.coef[3] == 0.0
        @test rc.se[3] == 0.0
        @test rc.rank == 3
    end

    @testset "Noabsorb and k=0" begin
        rn = ppmlhdfe(df, :y, [:x1, :x2, :x3]; absorb = nothing, verbose = -1)
        @test rn.converged && rn.noabsorb
        r0 = ppmlhdfe(df, :y, Symbol[]; absorb = "et it pair", verbose = -1)
        @test r0.converged && length(r0.coef) == 1
        @test isapprox(sum(r0.mu), sum(r0.y); rtol = 1e-8)
    end

    @testset "Separation: FE + Simplex + ReLU" begin
        rng = MersenneTwister(42)
        n = 400
        g1 = repeat(1:20, inner = 20)
        g2 = repeat(1:20, outer = 20)
        x1 = randn(rng, n)
        y = exp.(0.3 .* x1) .* (rand(rng, n) .< 0.85)
        # Force FE group g1==1 to all zeros (FE separation)
        y[g1 .== 1] .= 0.0
        # Force simplex separation dummy: 1 only on 5 rows where y==0
        sep_d = zeros(n)
        z_idx = findall(i -> y[i] == 0.0 && g1[i] > 1, 1:n)[1:min(5, end)]
        sep_d[z_idx] .= 1.0
        sdf = DataFrame(y = y, x1 = x1, sep_d = sep_d, g1 = g1, g2 = g2)
        rs = ppmlhdfe(sdf, :y, [:x1, :sep_d]; absorb = "g1 g2", separation = [:fe, :simplex, :relu], verbose = -1)
        @test rs.converged
        @test rs.separation_counts[:fe] > 0
        @test rs.num_singletons + rs.num_separated >= rs.separation_counts[:fe] + length(z_idx)
        @test rs.omitted[2] == true
    end

    @testset "Absorbed slopes (i.fe##c.t and i.fe#c.t)" begin
        rng = MersenneTwister(7)
        ni, T = 15, 6
        id = repeat(1:ni, inner = T)
        tm = repeat(1:T, outer = ni)
        x1 = randn(rng, ni * T)
        slope_true = randn(rng, ni) .* 0.1
        alpha_true = randn(rng, ni) .* 0.2
        y = exp.(alpha_true[id] .+ slope_true[id] .* tm .+ 0.5 .* x1) .* (0.5 .+ rand(rng, ni * T))
        gdf = DataFrame(y = y, x1 = x1, id = id, tm = Float64.(tm))
        rs = ppmlhdfe(gdf, :y, [:x1]; absorb = "id##c.tm", cluster = :id, d = true, savefe = true, verbose = -1)
        @test rs.converged
        @test isapprox(rs.coef[1], 0.5; atol = 0.2)
        @test length(rs.dof) == 2
        @test rs.fes !== nothing && size(rs.fes["id"], 2) == 2
    end

    @testset "ppml_fe_bias (3-way exact, 3-way approx, 2-way)" begin
        rng = MersenneTwister(123)
        ni, nj, T = 10, 10, 4
        rows = [(i, j, t) for i in 1:ni for j in 1:nj for t in 1:T if i != j]
        i_v = [r[1] for r in rows]
        j_v = [r[2] for r in rows]
        t_v = [r[3] for r in rows]
        n = length(rows)
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        mu_true = exp.(0.4 .* x1 .- 0.2 .* x2 .+ 0.1 .* sin.(i_v .+ t_v) .+ 0.1 .* cos.(j_v .- t_v))
        y = Float64.(floor.(mu_true .* (0.2 .+ 1.6 .* rand(rng, n))))
        bdf = DataFrame(y = y, x1 = x1, x2 = x2, i = i_v, j = j_v, t = t_v)

        r3 = ppmlhdfe(bdf, :y, [:x1, :x2]; absorb = "i#t j#t i#j", cluster = "i#j", d = true, tolerance = 1e-10, verbose = -1)
        b_ex = ppml_fe_bias(bdf, r3; i = :i, j = :j, t = :t, exact = true)
        b_ap = ppml_fe_bias(bdf, r3; i = :i, j = :j, t = :t, approx = true)
        @test b_ex.bias ≈ b_ap.bias atol = 1e-10
        @test all(isfinite, b_ex.se) && all(>(0), b_ex.se)
        @test all(isfinite, b_ap.se) && all(>(0), b_ap.se)

        r2 = ppmlhdfe(bdf, :y, [:x1, :x2]; absorb = "i#t j#t", cluster = "i#j", d = true, tolerance = 1e-10, verbose = -1)
        b2 = ppml_fe_bias(bdf, r2; i = :i, j = :j, t = :t, twoway = true)
        @test b2.twoway && all(==(0), b2.bias)
        @test all(isfinite, b2.se) && all(>(0), b2.se)
    end
end

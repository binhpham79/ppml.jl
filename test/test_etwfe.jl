using Test
using Random
using LinearAlgebra
using Statistics
using DataFrames
using PPML

@testset "ETWFE-PPML (Wooldridge 2023 / Nagengast-Yotov 2025)" begin
    rng = MersenneTwister(20250101)
    # Simulate a structural 3-way gravity panel with domestic flows (i == j), zeros,
    # staggered RTA adoption, and strongly growing dynamic treatment effects
    # (exact Nagengast & Yotov 2025 scenario where static TWFE is severely biased downward).
    n_c = 16
    years = collect(2000:2007)
    a_it = Dict((i, t) => 0.15 * randn(rng) for i in 1:n_c, t in years)
    a_jt = Dict((j, t) => 0.15 * randn(rng) for j in 1:n_c, t in years)
    a_ij = Dict((i, j) => (i == j ? 1.8 : -0.3) + 0.25 * randn(rng) for i in 1:n_c, j in 1:n_c)

    # Cohorts: 0 (never + all domestic flows), 2002, 2004, 2006 (plus 2000 = always-treated to test dropping)
    cohort_map = Dict{Tuple{Int, Int}, Int}()
    for i in 1:n_c, j in 1:n_c
        if i == j
            cohort_map[(i, j)] = 0
        else
            u = rand(rng)
            cohort_map[(i, j)] = u < 0.40 ? 0 : (u < 0.58 ? 2002 : (u < 0.78 ? 2004 : (u < 0.96 ? 2006 : 2000)))
        end
    end

    # True dynamic effect delta(g, s) = 0.20 + 0.12 * (s - g) for s >= g (cohort 2002 also +0.10 higher)
    true_delta(g, s) = (g == 0 || s < g) ? 0.0 : (0.20 + (g == 2002 ? 0.10 : 0.0) + 0.12 * (s - g))

    rows = NamedTuple[]
    for i in 1:n_c, j in 1:n_c, t in years
        g = cohort_map[(i, j)]
        rta = (g > 0 && t >= g) ? 1 : 0
        x_ctrl = randn(rng)
        delta = true_delta(g, t)
        eta = 1.0 + a_it[(i, t)] + a_jt[(j, t)] + a_ij[(i, j)] + 0.15 * x_ctrl + delta
        mu = exp(eta)
        # Poisson-like outcome with ~10% extra zeros
        y = (i != j && rand(rng) < 0.10) ? 0.0 : max(0.0, mu * exp(0.25 * randn(rng)))
        push!(rows, (exp = i, imp = j, year = t, gvar = g, rta = rta,
                     pair = i * 100 + j, x_ctrl = x_ctrl, y = y,
                     gvar_miss = g == 0 ? missing : g))
    end
    df = DataFrame(rows)

    @testset "Core recovery & TWFE downward bias check" begin
        # Static TWFE PPML on non-always-treated sample
        sub_twfe = df[df.gvar .!= 2000, :]
        twfe = ppmlhdfe(sub_twfe, :y, [:rta]; absorb = "exp#year imp#year exp#imp", cluster = "exp#imp", verbose = -1)

        res_ny = etwfe_ppml(df, :y; exporter = :exp, importer = :imp, tvar = :year, gvar = :gvar,
                            control = :notyet, tolerance = 1e-10, verbose = -1)
        res_tr = etwfe_ppml(df, :y; exporter = :exp, importer = :imp, tvar = :year, treat = :rta,
                            control = :notyet, tolerance = 1e-10, verbose = -1)

        @test res_ny.n_already_treated > 0
        @test res_ny.gap == 1
        @test res_ny.control == :notyet
        @test res_ny.cohorts == [2002, 2004, 2006]

        # gvar vs derived treat must produce bit-identical estimates
        @test res_ny.ppml.coef ≈ res_tr.ppml.coef atol = 1e-12
        @test res_ny.ppml.se ≈ res_tr.ppml.se atol = 1e-12

        # missing-encoded never-treated gvar works identically to 0-encoded
        res_miss = etwfe_ppml(df, :y; exporter = :exp, importer = :imp, tvar = :year, gvar = :gvar_miss,
                              control = :notyet, tolerance = 1e-10, verbose = -1)
        @test res_miss.ppml.coef ≈ res_ny.ppml.coef atol = 1e-12

        # Compute exact sample-weighted true ATT across post-treatment estimation cells
        active_post = [c for c in res_ny.cells if !c.omitted && c.is_post]
        tot_n = sum(c.n_est for c in active_post)
        true_att = sum(c.n_est * true_delta(c.g, c.s) for c in active_post) / tot_n

        agg_simple = aggregate(res_ny, :simple)
        @test length(agg_simple.rows) == 1
        @test abs(agg_simple.rows[1].estimate - true_att) < 0.08
        # Verify ETWFE beats static TWFE clearly when dynamic effects grow over time
        @test abs(agg_simple.rows[1].estimate - true_att) < abs(twfe.coef[1] - true_att)

        # Event, group, calendar, cell aggregations all sum weight shares properly
        for k in (:event, :group, :calendar, :cell)
            agg = aggregate(res_ny, k)
            @test !isempty(agg.rows)
            @test sum(r.weight_share for r in agg.rows) ≈ 1.0 atol = 1e-10
            @test size(agg.vcov) == (length(agg.rows), length(agg.rows))
        end
    end

    @testset "control = :never, pre-trends, anticipation & fake pre-trend rejection" begin
        res_nv = etwfe_ppml(df, :y; exporter = :exp, importer = :imp, tvar = :year, gvar = :gvar,
                            control = :never, tolerance = 1e-10, verbose = -1)
        @test res_nv.ref_event == -1
        @test res_nv.pretrend_test !== nothing
        @test res_nv.pretrend_test.df > 0
        @test res_nv.pretrend_test.p > 0.01 # true DGP satisfies parallel trends

        ev = aggregate(res_nv, :event)
        ref_rows = [r for r in ev.rows if r.is_ref]
        @test length(ref_rows) == 1 && ref_rows[1].key == -1 && ref_rows[1].estimate == 0.0
        @test any(r.key < -1 for r in ev.rows)
        @test ev.pretrend_test !== nothing

        # Window filter on :event
        ev_w = aggregate(res_nv, :event; window = (-2, 3))
        @test all(-2 <= r.key <= 3 for r in ev_w.rows)

        # Anticipation = 1 shifts ref_event to -2 and post start to s >= g - 1
        res_ant = etwfe_ppml(df, :y; exporter = :exp, importer = :imp, tvar = :year, gvar = :gvar,
                             control = :never, anticipation = 1, tolerance = 1e-10, verbose = -1)
        @test res_ant.ref_event == -2
        @test any(c.e == -1 && c.is_post for c in res_ant.cells)

        # Inject a strong fake pre-trend into cohort 2006 at t=2002..2004 -> test must reject
        df_bad = copy(df)
        mask_pre = (df_bad.gvar .== 2006) .& (df_bad.year .<= 2003)
        df_bad.y[mask_pre] .*= 0.35
        res_bad = etwfe_ppml(df_bad, :y; exporter = :exp, importer = :imp, tvar = :year, gvar = :gvar,
                             control = :never, tolerance = 1e-10, verbose = -1)
        @test res_bad.pretrend_test.p < 0.001
    end

    @testset "Reversals, zero-cell separation, no-never fallback & 5-year gap" begin
        df_rev = copy(df)
        idx_r = findfirst(i -> df_rev.gvar[i] == 2002 && df_rev.year[i] == 2006, 1:nrow(df_rev))
        df_rev.rta[idx_r] = 0
        @test_throws ErrorException etwfe_ppml(df_rev, :y; exporter = :exp, importer = :imp, tvar = :year,
                                               treat = :rta, reversals = :error, verbose = -1)
        r_abs = etwfe_ppml(df_rev, :y; exporter = :exp, importer = :imp, tvar = :year,
                           treat = :rta, reversals = :absorbing, verbose = -1)
        @test r_abs.n_dropped_reversals == 0
        r_sp = etwfe_ppml(df_rev, :y; exporter = :exp, importer = :imp, tvar = :year,
                          treat = :rta, reversals = :first_spell, verbose = -1)
        @test r_sp.n_dropped_reversals >= 1

        # All-zero cohort-time cell dropped upfront and excluded from aggregations
        df_zero = copy(df)
        df_zero.y[(df_zero.gvar .== 2006) .& (df_zero.year .== 2007)] .= 0.0
        r_z = etwfe_ppml(df_zero, :y; exporter = :exp, importer = :imp, tvar = :year, gvar = :gvar, verbose = -1)
        @test r_z.n_dropped_zero_cells >= 1
        @test any(c.g == 2006 && c.s == 2007 && c.omitted for c in r_z.cells)

        # No never-treated units -> warns, drops t >= g_max, uses g_max as control
        df_nn = df[df.gvar .> 0, :]
        r_nn = @test_logs (:warn, r"No never-treated") etwfe_ppml(
            df_nn, :y; exporter = :exp, importer = :imp, tvar = :year, gvar = :gvar, verbose = 0
        )
        @test r_nn.no_never_treated
        @test r_nn.n_dropped_no_never_tail > 0
        @test maximum(r_nn.periods) < 2006

        # 5-year interval gravity panel (gap auto-detected = 5)
        df_5 = copy(df)
        df_5.year5 = 1990 .+ 5 .* (df_5.year .- 2000)
        df_5.gvar5 = ifelse.(df_5.gvar .== 0, 0, 1990 .+ 5 .* (df_5.gvar .- 2000))
        r_5 = etwfe_ppml(df_5, :y; exporter = :exp, importer = :imp, tvar = :year5, gvar = :gvar5,
                         control = :never, verbose = -1)
        @test r_5.gap == 5
        @test r_5.ref_event == -5
    end

    @testset "Scales, delta-method gradient check, weights & controls" begin
        res = etwfe_ppml(df, :y; exporter = :exp, importer = :imp, tvar = :year, gvar = :gvar,
                         controls = [:x_ctrl], tolerance = 1e-10, verbose = -1)

        a_log = aggregate(res, :simple; scale = :log)
        a_poa = aggregate(res, :simple; scale = :pct_of_avg)
        a_avp = aggregate(res, :simple; scale = :avg_pct)
        a_lvl = aggregate(res, :simple; scale = :level)
        a_pct100 = aggregate(res, :simple; scale = :pct_of_avg, pct100 = true)

        @test a_poa.rows[1].estimate ≈ exp(a_log.rows[1].estimate) - 1.0 atol = 1e-12
        @test a_poa.rows[1].se ≈ exp(a_log.rows[1].estimate) * a_log.rows[1].se atol = 1e-12
        @test a_pct100.rows[1].estimate ≈ 100.0 * a_poa.rows[1].estimate atol = 1e-10
        # Jensen's inequality: E[exp(δ) - 1] >= exp(E[δ]) - 1
        @test a_avp.rows[1].estimate >= a_poa.rows[1].estimate - 1e-12
        @test isfinite(a_lvl.rows[1].estimate) && a_lvl.rows[1].se > 0.0

        # Alternate weighting schemes
        for w in (:obs, :equal, :cohort_equal, :baseline_trade)
            ag = aggregate(res, :simple; weights = w)
            @test isfinite(ag.rows[1].estimate) && ag.rows[1].se > 0.0
        end
        # Custom cell weight Dict
        custom_d = Dict((c.g, c.s) => 1.0 for c in res.cells if !c.omitted && c.is_post)
        @test aggregate(res, :simple; weights = custom_d).rows[1].estimate ≈
              aggregate(res, :simple; weights = :equal).rows[1].estimate atol = 1e-12

        # Generic panel API (ivar/tvar) + het_controls
        res_het = etwfe_ppml(df, :y; ivar = :pair, tvar = :year, gvar = :gvar,
                             het_controls = [:x_ctrl], tolerance = 1e-10, verbose = -1)
        @test res_het.ppml.converged
        @test isfinite(aggregate(res_het, :simple; scale = :level).rows[1].se)
    end

    @testset "Integration: print_results, to_dataframe, lincom, esttab" begin
        res = etwfe_ppml(df, :y; exporter = :exp, importer = :imp, tvar = :year, gvar = :gvar,
                         control = :never, tolerance = 1e-10, verbose = -1)
        ev = aggregate(res, :event)
        smp = aggregate(res, :simple)

        io1 = IOBuffer(); print_results(res; io = io1)
        s1 = String(take!(io1))
        @test occursin("ETWFE-PPML Estimation Summary", s1)
        @test occursin("Pre-trend test", s1)

        io2 = IOBuffer(); print_results(ev; io = io2)
        s2 = String(take!(io2))
        @test occursin("Event-Study ATT", s2) && occursin("(base)", s2)

        edf = to_dataframe(ev)
        cdf = to_dataframe(res)
        @test nrow(edf) == length(ev.rows) && hasproperty(edf, :estimate)
        @test nrow(cdf) == length(res.cells) && hasproperty(cdf, :g)

        lc = lincom(res, "_etwfe_g2002_t2002 + _etwfe_g2002_t2003"; label = "2002 sum")
        @test lc.expr == "2002 sum" && isfinite(lc.se)

        io3 = IOBuffer()
        tbl = esttab([res, ev, smp];
                     starlevels = ["*" => 0.10, "**" => 0.05, "***" => 0.01],
                     stats = [:N, :N_clust],
                     io = io3)
        s3 = String(take!(io3))
        @test occursin("ATT", s3) && occursin("e=+0", s3)
    end
end

# Stata-style reporting for both ppmlhdfe and ppml_fe_bias
# (Shared formatting helpers live in src/formatting.jl)

"""
    print_results(r::PPMLResult; eform=false, irr=false, level=95.0, io=stdout)

Prints a Stata-identical `ppmlhdfe` estimation table including omitted variables,
optional exponentiated coefficients (`eform`/`irr`), multi-way cluster banner,
and absorbed degrees-of-freedom table.
"""
function print_results(r::PPMLResult; eform::Bool = false, irr::Bool = false,
                       level::Float64 = 95.0, io::IO = stdout)
    use_eform = eform || irr
    title = r.noabsorb ? "PPML regression" : "HDFE PPML regression"
    abs_line = r.noabsorb ? "" : "Absorbing $(length(r.absvars)) HDFE group$(length(r.absvars) > 1 ? "s" : "")"
    left = [title,
            abs_line,
            "Statistics robust to heteroskedasticity",
            @sprintf("Deviance             = %12s", @sprintf("%.10g", r.deviance)),
            @sprintf("Log pseudolikelihood = %12s", @sprintf("%.10g", r.ll))]
    right = [("No. of obs", fmt_commas(r.nobs)),
             ("Residual df", fmt_commas(r.df_resid)),
             ("Wald chi2($(r.df_m))", isnan(r.chi2) ? "." : @sprintf("%.2f", r.chi2)),
             ("Prob > chi2", isnan(r.chi2) ? "." : @sprintf("%.4f", chi2_tail(r.chi2, r.df_m))),
             ("Pseudo R2", @sprintf("%.4f", r.r2_p))]
    for (l, (name, val)) in zip(left, right)
        @printf(io, "%-50s%-15s= %10s\n", l, name, val)
    end
    if r.num_singletons > 0
        println(io, "(dropped $(fmt_commas(r.num_singletons)) singleton observations)")
    end
    if r.num_separated > 0
        println(io, "(dropped $(fmt_commas(r.num_separated)) separated observations)")
    end
    if r.psd_fixed
        println(io, "Warning: VCV matrix was non-PSD; Cameron-Gelbach-Miller adjustment applied.")
    end
    rule(c) = println(io, "─"^13, c, "─"^64)
    println(io)
    if r.n_clust !== nothing
        cstr = join(r.clustervars, " ")
        @printf(io, "Number of clusters (%s) = %s\n", cstr, fmt_commas(r.n_clust))
        if r.n_clustervars > 1
            for (cname, ng) in zip(r.clustervars, r.n_clust_list)
                @printf(io, "  clusters (%s) = %s\n", cname, fmt_commas(ng))
            end
        end
        println(io, lpad("(Std. err. adjusted for $(fmt_commas(r.n_clust)) clusters in $cstr)", 78))
    end
    # Critical value for confidence interval
    alpha = (100.0 - level) / 100.0
    q = _inv_normal_upper(alpha / 2.0)

    rule("┬")
    @printf(io, "%12s │ %11s %10s\n", "", "", "Robust")
    coef_hdr = use_eform ? "IRR" : "Coefficient"
    ci_hdr = "[$(Int(round(level)))% conf. interval]"
    @printf(io, "%12s │ %11s %10s %8s %7s %24s\n", r.depvar, coef_hdr, "std. err.", "z", "P>|z|", ci_hdr)
    rule("┼")
    for i in eachindex(r.varnames)
        name = length(r.varnames[i]) > 12 ? r.varnames[i][1:12] : r.varnames[i]
        b = r.coef[i]
        se = r.se[i]
        if r.omitted[i]
            @printf(io, "%12s │ %11s %10s\n", name, "0", "(omitted)")
            continue
        end
        z = se > 0.0 ? b / se : NaN
        p = normal_pvalue(z)
        if use_eform
            disp_b = exp(b)
            disp_se = disp_b * se
            lo = exp(b - q * se)
            hi = exp(b + q * se)
        else
            disp_b = b
            disp_se = se
            lo = b - q * se
            hi = b + q * se
        end
        @printf(io, "%12s │ %11s %10s %8.2f %7.3f %12s %11s\n",
                name, fmt_g(disp_b), fmt_g(disp_se), z, p, fmt_g(lo), fmt_g(hi))
    end
    rule("┴")
    if !isempty(r.dof) && !r.noabsorb
        println(io, "\nAbsorbed degrees of freedom:")
        rule("┬")
        @printf(io, "%12s │ %10s %12s %13s\n", "Absorbed FE", "Categories", "- Redundant", "= Num. Coefs")
        rule("┼")
        for d in r.dof
            nm = length(d.name) > 12 ? d.name[1:12] : d.name
            flag = d.nested ? "*" : (d.exact ? "" : "?")
            @printf(io, "%12s │ %10d %12d %13d %s\n", nm, d.categories, d.redundant, d.coefs, flag)
        end
        rule("┴")
        any(d.nested for d in r.dof) && println(io, "* = FE nested within cluster; treated as redundant for DoF computation")
        any(!d.exact for d in r.dof) && println(io, "? = number of redundant parameters may be higher")
    end
end

"""
    print_results(r::RegHDFEResult; level=95.0, io=stdout)

Prints a Stata-identical `reghdfe` estimation table including Student-`t` statistics,
`F(df_m, df_r)`, `R-squared`, `Adj R-squared`, `Within R-sq.`, `Root MSE`, cluster banner,
and absorbed degrees-of-freedom table.
"""
function print_results(r::RegHDFEResult; level::Float64 = 95.0, io::IO = stdout)
    title = r.noabsorb ? "Linear regression" : "HDFE Linear regression"
    abs_line = r.noabsorb ? "" : "Absorbing $(length(r.absvars)) HDFE group$(length(r.absvars) > 1 ? "s" : "")"
    vce_line = r.vcetype == :cluster ? "Statistics robust to clustering" :
               (r.vcetype == :robust ? "Statistics robust to heteroskedasticity" : "")
    dfr_hdr = isinteger(r.df_resid) ? string(Int(round(r.df_resid))) : @sprintf("%.1f", r.df_resid)
    pF = (isfinite(r.F) && r.df_m > 0 && r.df_resid > 0) ? f_tail(r.F, r.df_m, r.df_resid) : NaN
    left = [title, abs_line, vce_line, "", "", ""]
    right = [("Number of obs", fmt_commas(r.nobs)),
             ("F($(r.df_m), $dfr_hdr)", isnan(r.F) ? "." : @sprintf("%.2f", r.F)),
             ("Prob > F", isnan(pF) ? "." : @sprintf("%.4f", pF)),
             ("R-squared", isnan(r.r2) ? "." : @sprintf("%.4f", r.r2)),
             ("Adj R-squared", isnan(r.r2_a) ? "." : @sprintf("%.4f", r.r2_a)),
             ("Within R-sq.", isnan(r.r2_within) ? "." : @sprintf("%.4f", r.r2_within))]
    for (l, (name, val)) in zip(left, right)
        @printf(io, "%-50s%-15s= %10s\n", l, name, val)
    end
    @printf(io, "%-50s%-15s= %10s\n", "", "Root MSE", isnan(r.rmse) ? "." : @sprintf("%.4f", r.rmse))
    if r.num_singletons > 0
        println(io, "(dropped $(fmt_commas(r.num_singletons)) singleton observations)")
    end
    if r.psd_fixed
        println(io, "Warning: VCV matrix was non-PSD; Cameron-Gelbach-Miller adjustment applied.")
    end
    rule(c) = println(io, "─"^13, c, "─"^64)
    println(io)
    if r.n_clust !== nothing
        cstr = join(r.clustervars, " ")
        @printf(io, "Number of clusters (%s) = %s\n", cstr, fmt_commas(r.n_clust))
        if r.n_clustervars > 1
            for (cname, ng) in zip(r.clustervars, r.n_clust_list)
                @printf(io, "  clusters (%s) = %s\n", cname, fmt_commas(ng))
            end
        end
        println(io, lpad("(Std. err. adjusted for $(fmt_commas(r.n_clust)) clusters in $cstr)", 78))
    end
    alpha = (100.0 - level) / 100.0
    q = r.df_resid > 0.0 ? inv_t_upper(alpha / 2.0, r.df_resid) : _inv_normal_upper(alpha / 2.0)

    rule("┬")
    se_hdr = r.vcetype == :unadjusted ? "" : "Robust"
    @printf(io, "%12s │ %11s %10s\n", "", "", se_hdr)
    ci_hdr = "[$(Int(round(level)))% conf. interval]"
    @printf(io, "%12s │ %11s %10s %8s %7s %24s\n", r.depvar, "Coefficient", "std. err.", "t", "P>|t|", ci_hdr)
    rule("┼")
    for i in eachindex(r.varnames)
        name = length(r.varnames[i]) > 12 ? r.varnames[i][1:12] : r.varnames[i]
        b = r.coef[i]
        se = r.se[i]
        if r.omitted[i]
            @printf(io, "%12s │ %11s %10s\n", name, "0", "(omitted)")
            continue
        end
        t = se > 0.0 ? b / se : NaN
        p = t_pvalue(t, r.df_resid)
        lo = b - q * se
        hi = b + q * se
        @printf(io, "%12s │ %11s %10s %8.2f %7.3f %12s %11s\n",
                name, fmt_g(b), fmt_g(se), t, p, fmt_g(lo), fmt_g(hi))
    end
    rule("┴")
    if !isempty(r.dof) && !r.noabsorb
        println(io, "\nAbsorbed degrees of freedom:")
        rule("┬")
        @printf(io, "%12s │ %10s %12s %13s\n", "Absorbed FE", "Categories", "- Redundant", "= Num. Coefs")
        rule("┼")
        for d in r.dof
            nm = length(d.name) > 12 ? d.name[1:12] : d.name
            flag = d.nested ? "*" : (d.exact ? "" : "?")
            @printf(io, "%12s │ %10d %12d %13d %s\n", nm, d.categories, d.redundant, d.coefs, flag)
        end
        rule("┴")
        any(d.nested for d in r.dof) && println(io, "* = FE nested within cluster; treated as redundant for DoF computation")
        any(!d.exact for d in r.dof) && println(io, "? = number of redundant parameters may be higher")
    end
end

"""
    print_results(agg::ETWFEAgg; io=stdout)

Prints an aggregated ETWFE-PPML table (`:simple`, `:event`, `:group`, `:calendar`, or `:cell`)
in Stata `jwdid` / `estat` style, including reference period markers, observation counts,
aggregation weight shares, and (when present) the joint pre-trend Wald test.
"""
function print_results(agg::ETWFEAgg; io::IO = stdout)
    kind_lbl = Dict(
        :simple   => "Overall ATT",
        :event    => "Event-Study ATT",
        :group    => "Cohort-Specific ATT",
        :calendar => "Calendar-Time ATT",
        :cell     => "Cohort-Time Cells ATT(g,t)",
    )[agg.kind]
    scale_lbl = if agg.scale == :log
        "log index"
    elseif agg.scale == :pct_of_avg
        agg.pct100 ? "pct of avg (%)" : "exp(avg)-1"
    elseif agg.scale == :avg_pct
        agg.pct100 ? "avg pct (%)" : "avg(exp-1)"
    else
        "level (ASF)"
    end
    println(io, "\nETWFE-PPML — $kind_lbl  [scale=$scale_lbl, weights=$(agg.weighting), N=$(fmt_commas(agg.nobs))" *
                (agg.n_clust === nothing ? "" : ", clusters=$(fmt_commas(agg.n_clust))") * "]")
    rule(c) = println(io, "─"^14, c, "─"^78)
    rule("┬")
    ci_hdr = "[$(Int(round(agg.level)))% conf. interval]"
    @printf(io, "%13s │ %11s %10s %8s %7s %23s %7s %6s\n",
            agg.depvar, "Estimate", "Std. err.", "z", "P>|z|", ci_hdr, "Obs", "Wt")
    rule("┼")
    for r in agg.rows
        lbl = length(r.label) > 13 ? r.label[1:13] : r.label
        if r.is_ref
            @printf(io, "%13s │ %11s %10s\n", lbl, "0", "(base)")
        else
            wt_s = r.weight_share > 0.0 ? @sprintf("%.3f", r.weight_share) : ""
            @printf(io, "%13s │ %11s %10s %8.2f %7.3f %11s %11s %7s %6s\n",
                    lbl, fmt_g(r.estimate), fmt_g(r.se), r.z, r.p,
                    fmt_g(r.ci_lo), fmt_g(r.ci_hi), fmt_commas(r.n_obs), wt_s)
        end
    end
    rule("┴")
    if agg.pretrend_test !== nothing
        pt = agg.pretrend_test
        @printf(io, "Pre-trend test: chi2(%d) = %.4f, Prob > chi2 = %.4f  [%s]\n",
                pt.df, pt.chi2, pt.p, pt.label)
    end
end

"""
    print_results(r::ETWFEResult; io=stdout)

Prints an `ETWFEResult` diagnostic summary followed by the overall `:simple` ATT table.
"""
function print_results(r::ETWFEResult; io::IO = stdout)
    n_active = count(c -> !c.omitted, r.cells)
    n_omit = count(c -> c.omitted, r.cells)
    println(io, "ETWFE-PPML Estimation Summary (Wooldridge 2023 / Nagengast & Yotov 2025)")
    println(io, "─"^78)
    @printf(io, "  Depvar: %-16s  Control: %-8s  Gap: %d  Anticipation: %d\n",
            r.ppml.depvar, String(r.control), r.gap, r.anticipation)
    @printf(io, "  Active cohorts (%d): %s\n", length(r.cohorts),
            length(r.cohorts) <= 10 ? join(r.cohorts, ", ") :
            "$(r.cohorts[1])..$(r.cohorts[end]) ($(length(r.cohorts)) cohorts)")
    @printf(io, "  Cells: %d estimated, %d omitted/zero   |   N = %s   |   Never-treated obs = %s\n",
            n_active, n_omit, fmt_commas(r.ppml.nobs), fmt_commas(r.n_never_treated))
    if r.n_already_treated > 0 || r.n_dropped_reversals > 0 || r.n_dropped_no_never_tail > 0
        @printf(io, "  Excluded: already-treated = %d, reversals = %d, no-never tail = %d\n",
                r.n_already_treated, r.n_dropped_reversals, r.n_dropped_no_never_tail)
    end
    @printf(io, "  Absorbed FEs: %s   |   Cluster: %s%s\n",
            join(r.ppml.absvars, " "),
            isempty(r.ppml.clustervars) ? "robust" : join(r.ppml.clustervars, " "),
            r.ppml.n_clust === nothing ? "" : " ($(fmt_commas(r.ppml.n_clust)))")
    print_results(aggregate(r, :simple); io = io)
    if r.pretrend_test !== nothing && r.control == :never
        pt = r.pretrend_test
        @printf(io, "Joint all-cell pre-trend test: chi2(%d) = %.4f, Prob > chi2 = %.4f\n",
                pt.df, pt.chi2, pt.p)
    end
end

"""
    print_bias_results(r::BiasResult; io=stdout)

Prints the 4 `frmttable`-style output tables matching Stata's `ppml_fe_bias`:
1. `beta` + SEs (3-way or 2-way)
2. no `beta` + SEs
3. `beta` + `nosterr`
4. no `beta` + `nosterr`
"""
function print_bias_results(r::BiasResult; io::IO = stdout)
    se_note = r.n_t == 1 ? "Robust standard errors" : "Standard errors clustered by pair"
    mode = r.twoway ? "Two-way" : (r.approx ? "Three-way (approx)" : "Three-way (exact)")
    println(io, "\nBias Correction Results — $mode  [N=$(fmt_commas(r.n_obs)), pairs=$(fmt_commas(r.n_panels)), I=$(r.n_i), J=$(r.n_j), T=$(r.n_t)]")
    rule_len = r.beta !== nothing && !r.nosterr ? (r.twoway ? 58 : 74) : 52
    println(io, "─"^rule_len)

    if !r.nosterr && r.beta !== nothing
        if r.twoway
            @printf(io, "%12s │ %14s %14s %14s\n", "", "original", "adjusted SEs", "bias-corrected")
            println(io, "─"^rule_len)
            for k in eachindex(r.xvars)
                nm = r.xvars[k][1:min(end, 12)]
                b_adj = r.adj_beta[k]
                se_adj = r.se[k]
                st = _stars(se_adj > 0 ? b_adj / se_adj : NaN)
                @printf(io, "%12s │ %14.7f %14.7f %14.7f%s\n", nm, r.beta[k], se_adj, b_adj, st)
                @printf(io, "%12s │ (%12.7f) %14s (%12.7f)\n", "", r.orig_se[k], "", se_adj)
            end
        else
            @printf(io, "%12s │ %14s %14s %14s %14s\n", "", "original", "bias", "adjusted SEs", "bias-corrected")
            println(io, "─"^rule_len)
            for k in eachindex(r.xvars)
                nm = r.xvars[k][1:min(end, 12)]
                b_adj = r.adj_beta[k]
                se_adj = r.se[k]
                st = _stars(se_adj > 0 ? b_adj / se_adj : NaN)
                @printf(io, "%12s │ %14.7f %14.7f %14.7f %14.7f%s\n", nm, r.beta[k], r.bias[k], se_adj, b_adj, st)
                @printf(io, "%12s │ (%12.7f) %14s %14s (%12.7f)\n", "", r.orig_se[k], "", "", se_adj)
            end
        end
        println(io, "─"^rule_len)
        println(io, "$se_note, using a local de-biasing adjustment")
        println(io, "to account for estimation noise in the $(r.i_name)-$(r.t_name) and $(r.j_name)-$(r.t_name) fixed effects.")
        println(io, "* p<0.10; ** p<0.05; *** p<0.01")
    elseif !r.nosterr && r.beta === nothing
        if r.twoway
            @printf(io, "%12s │ %14s\n", "", "adjusted SE")
            println(io, "─"^rule_len)
            for k in eachindex(r.xvars)
                @printf(io, "%12s │ %14.7f\n", r.xvars[k][1:min(end, 12)], r.se[k])
            end
        else
            @printf(io, "%12s │ %14s %14s\n", "", "bias", "adjusted SE")
            println(io, "─"^rule_len)
            for k in eachindex(r.xvars)
                @printf(io, "%12s │ %14.7f %14.7f\n", r.xvars[k][1:min(end, 12)], r.bias[k], r.se[k])
            end
        end
        println(io, "─"^rule_len)
        println(io, "$se_note, using a local de-biasing adjustment.")
    elseif r.nosterr && r.beta !== nothing
        @printf(io, "%12s │ %14s %14s %14s\n", "", "original", "bias", "bias-corrected")
        println(io, "─"^rule_len)
        for k in eachindex(r.xvars)
            @printf(io, "%12s │ %14.7f %14.7f %14.7f\n",
                    r.xvars[k][1:min(end, 12)], r.beta[k], r.bias[k], r.adj_beta[k])
        end
        println(io, "─"^rule_len)
    else
        @printf(io, "%12s │ %14s\n", "", "bias")
        println(io, "─"^rule_len)
        for k in eachindex(r.xvars)
            @printf(io, "%12s │ %14.7f\n", r.xvars[k][1:min(end, 12)], r.bias[k])
        end
        println(io, "─"^rule_len)
    end
end

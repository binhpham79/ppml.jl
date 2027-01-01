# Comprehensive tests verifying Stata `esttab` (v2.0.6) format parity + lincom/wald_test
using Test
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)
using DataFrames, CSV, LinearAlgebra, Random
include(joinpath(@__DIR__, "..", "src", "PPML.jl"))
using .PPML

@testset "lincom, wald_test & Stata-compatible esttab Tests" begin
    df = CSV.read(joinpath(@__DIR__, "..", "test_data.csv"), DataFrame)
    df.x_dup = df.x1 .+ 2.0 .* df.x2
    df.x1_alt = copy(df.x1)

    m1 = ppmlhdfe(df, :y, [:x1, :x2]; absorb = "et it", cluster = :pair, verbose = -1)
    m2 = ppmlhdfe(df, :y, [:x1, :x2, :x3]; absorb = "et it pair", cluster = :pair, verbose = -1)
    m3 = ppmlhdfe(df, :y, [:x1_alt, :x2, :x_dup, :x3]; absorb = "et it pair", cluster = :pair, verbose = -1)

    @testset "lincom & wald_test" begin
        lc1 = lincom(m2, "x1 + x2")
        @test lc1.estimate ≈ m2.coef[1] + m2.coef[2] atol = 1e-12
        @test lc1.se ≈ sqrt(m2.vcov[1, 1] + m2.vcov[2, 2] + 2.0 * m2.vcov[1, 2]) atol = 1e-12

        lc2 = lincom(m2, "2*x1 - 0.5*x3")
        c = [2.0, 0.0, -0.5, 0.0]
        @test lc2.estimate ≈ dot(c, m2.coef) atol = 1e-12
        @test lc2.se ≈ sqrt(dot(c, m2.vcov * c)) atol = 1e-12

        lc3 = lincom(m2, [:x1 => 1.0, :x2 => 1.0]; eform = true)
        @test lc3.estimate ≈ exp(lc1.estimate) atol = 1e-12
        @test lc3.se ≈ exp(lc1.estimate) * lc1.se atol = 1e-12

        lc4 = lincom(m2, "x1 / 2 + 1e-2*x2")
        @test lc4.estimate ≈ dot([0.5, 0.01, 0.0, 0.0], m2.coef) atol = 1e-12

        w1 = wald_test(m2, [:x1, :x2, :x3])
        @test w1.df == 3 && isapprox(w1.chi2, m2.chi2; rtol = 1e-8)

        w2 = wald_test(m2, [1.0 -1.0 0.0 0.0], [0.0]; label = "x1 = x2")
        @test w2.df == 1 && isapprox(w2.chi2, lincom(m2, "x1 - x2").z^2; rtol = 1e-8)
    end

    @testset "Stata-exact format verification across all backends" begin
        dir = mktempdir()
        # Standard esttab call matching Stata: esttab m1 m2, se b(4) se(4) pr2 title("Sample Table")
        tbl = esttab([m1, m2]; title = "Sample Table", b_digits = 4, se_digits = 4,
                     stats = [:N, :pr2], print_output = false)
        tbl_plain = esttab([m1, m2]; plain = true, b_digits = 4, se_digits = 4,
                           mtitles = ["m1", "m2"], show_depvars = false,
                           stats = [:N, :pr2], print_output = false)

        # 1. Fixed
        p_fix = joinpath(dir, "out.txt")
        esttab(tbl; using_file = p_fix, format = :fixed)
        fix_txt = read(p_fix, String)
        @test occursin("0.6807***", fix_txt)
        @test occursin("(0.0183)", fix_txt)
        @test occursin("pseudo R-sq", fix_txt)
        @test occursin("0.472", fix_txt) && occursin("0.586", fix_txt)
        @test occursin("7200", fix_txt)
        @test occursin("Standard errors in parentheses", fix_txt)
        @test occursin("* p<0.05, ** p<0.01, *** p<0.001", fix_txt)

        # 2. Tab
        p_tab = joinpath(dir, "out.tsv")
        esttab(tbl; using_file = p_tab, format = :tab)
        tab_txt = read(p_tab, String)
        @test occursin("x1\t0.6807***\t0.4603***", tab_txt)
        @test occursin("\t(0.0183)\t(0.0193)", tab_txt)
        @test occursin("pseudo R-sq\t0.472\t0.586", tab_txt)

        # 3. CSV (Stata Excel-safe formula format: ="...")
        p_csv = joinpath(dir, "out.csv")
        esttab(tbl; using_file = p_csv, format = :csv)
        csv_txt = read(p_csv, String)
        @test occursin("=\"x1\",=\"0.6807***\",=\"0.4603***\"", csv_txt)
        @test occursin("=\"\",=\"(0.0183)\",=\"(0.0193)\"", csv_txt)
        @test occursin("=\"N\",=\"7200\",=\"7200\"", csv_txt)
        @test occursin("=\"pseudo R-sq\",=\"0.472\",=\"0.586\"", csv_txt)
        @test occursin("=\"Standard errors in parentheses\"", csv_txt)
        @test occursin("=\"* p<0.05, ** p<0.01, *** p<0.001\"", csv_txt)

        # 4. CSV plain (no =, no stars, no parens, 4-digit pr2)
        p_csvp = joinpath(dir, "out_plain.csv")
        esttab(tbl_plain; using_file = p_csvp, format = :csv)
        csvp_txt = read(p_csvp, String)
        @test occursin("\"x1\",\"0.6807\",\"0.4603\"", csvp_txt)
        @test occursin("\"\",\"0.0183\",\"0.0193\"", csvp_txt)
        @test occursin("\"pseudo R-sq\",\"0.4716\",\"0.5862\"", csvp_txt)
        @test !occursin("=\"", csvp_txt) && !occursin("*", csvp_txt)

        # 5. Semicolon CSV (scsv)
        p_scsv = joinpath(dir, "out_scsv.csv")
        esttab(tbl; using_file = p_scsv, scsv = true)
        @test occursin("=\"x1\";=\"0.6807***\";=\"0.4603***\"", read(p_scsv, String))

        # 6. LaTeX (plain tex: \hline\hline, \def\sym, \sym{***}, \multicolumn, \(N\))
        p_tex = joinpath(dir, "out.tex")
        esttab(tbl; using_file = p_tex, format = :tex)
        tex_txt = read(p_tex, String)
        @test occursin("\\begin{table}[htbp]\\centering", tex_txt)
        @test occursin("\\def\\sym#1{\\ifmmode^{#1}\\else\\(^{#1}\\)\\fi}", tex_txt)
        @test occursin("\\caption{Sample Table}", tex_txt)
        @test occursin("\\begin{tabular}{l*{2}{c}}", tex_txt)
        @test occursin("\\hline\\hline", tex_txt)
        @test occursin("\\multicolumn{1}{c}{(1)}", tex_txt)
        @test occursin("0.6807\\sym{***}", tex_txt)
        @test occursin("[1em]", tex_txt)
        @test occursin("\\_cons", tex_txt)
        @test occursin("\\(N\\)", tex_txt)
        @test occursin("pseudo \\(R^{2}\\)", tex_txt)
        @test occursin("\\multicolumn{3}{l}{\\footnotesize \\sym{*} \\(p<0.05\\), \\sym{**} \\(p<0.01\\), \\sym{***} \\(p<0.001\\)}\\\\", tex_txt)

        # 7. LaTeX booktabs
        p_bt = joinpath(dir, "out_bt.tex")
        esttab(tbl; using_file = p_bt, booktabs = true)
        bt_txt = read(p_bt, String)
        @test occursin("\\toprule", bt_txt)
        @test occursin("\\midrule", bt_txt)
        @test occursin("\\addlinespace", bt_txt)
        @test occursin("\\bottomrule", bt_txt)
        @test occursin("0.6807\\sym{***}", bt_txt)

        # 8. LaTeX fragment
        p_frag = joinpath(dir, "out_frag.tex")
        esttab(tbl; using_file = p_frag, booktabs = true, fragment = true)
        frag_txt = read(p_frag, String)
        @test !occursin("\\begin{table}", frag_txt)
        @test !occursin("\\begin{tabular}", frag_txt)
        @test !occursin("\\toprule", frag_txt)
        @test occursin("\\midrule", frag_txt)
        @test occursin("0.6807\\sym{***}", frag_txt)

        # 9. LaTeX page (standalone document)
        p_page = joinpath(dir, "out_page.tex")
        esttab(tbl; using_file = p_page, booktabs = true, page = true)
        page_txt = read(p_page, String)
        @test occursin("\\documentclass{article}", page_txt)
        @test occursin("\\usepackage{booktabs}", page_txt)
        @test occursin("\\end{document}", page_txt)

        # 10. RTF (exact Stata esttab Word header & borders)
        p_rtf = joinpath(dir, "out.rtf")
        esttab(tbl; using_file = p_rtf, format = :rtf)
        rtf_txt = read(p_rtf, String)
        @test occursin("{\\rtf1\\ansi\\deff0 {\\fonttbl{\\f0\\fnil Times New Roman;}}", rtf_txt)
        @test occursin("\\deflang1033\\plain\\fs24", rtf_txt)
        @test occursin("{\\pard\\keepn\\ql Sample Table\\par}", rtf_txt)
        @test occursin("\\clbrdrt\\brdrw10\\brdrs", rtf_txt)
        @test occursin("0.6807{\\super ***}", rtf_txt)
        @test occursin("{\\i N}", rtf_txt)
        @test occursin("pseudo {\\i R}{\\super 2}", rtf_txt)
        @test occursin("{\\super *} {\\i p} < 0.05", rtf_txt)

        # 11. HTML (exact Stata esttab HTML structure)
        p_html = joinpath(dir, "out.html")
        esttab(tbl; using_file = p_html, format = :html)
        html_txt = read(p_html, String)
        @test occursin("<table border=\"0\" width=\"*\">", html_txt)
        @test occursin("<caption>Sample Table</caption>", html_txt)
        @test occursin("<tr><td colspan=3><hr></td></tr>", html_txt)
        @test occursin("<tr><td colspan=3>&nbsp;</td></tr>", html_txt)
        @test occursin("0.6807<sup>***</sup>", html_txt)
        @test occursin("<i>N</i>", html_txt)
        @test occursin("pseudo <i>R</i><sup>2</sup>", html_txt)
        @test occursin("<sup>*</sup> <i>p</i> < 0.05", html_txt)

        # 12. Tidy numeric CSV (Julia bonus mode for plotting / programmatic parsing)
        p_num = joinpath(dir, "num.csv")
        esttab(tbl; using_file = p_num, csv_mode = :numeric)
        ndf = CSV.read(p_num, DataFrame)
        @test hasproperty(ndf, :b) && hasproperty(ndf, :se) && hasproperty(ndf, :p)
        @test nrow(ndf) == 7

        # 13. Markdown
        p_md = joinpath(dir, "out.md")
        esttab(tbl; using_file = p_md, format = :md)
        md_txt = read(p_md, String)
        @test occursin("| :--- |", md_txt) && occursin("0.6807***", md_txt)
    end

    @testset "EstStore, options, BiasResult mixing & multi-panel" begin
        store = EstStore()
        eststo!(store, m1; name = "2-way")
        eststo!(store, m2; name = "3-way")
        eststo!(store, m3; name = "Collinear")
        @test length(store) == 3

        io = IOBuffer()
        tbl = esttab(store;
                     mgroups = ["Baseline" => 1:2, "Check" => 3:3],
                     rename = [:x1_alt => :x1],
                     coeflabels = Dict("x1" => "Policy × Post (18–21)"),
                     addrows = ["x1 + x2" => [lincom(m1, "x1 + x2"), lincom(m2, "x1 + x2"), nothing],
                                "Wald" => [wald_test(m1, [:x1, :x2]), wald_test(m2, [:x1, :x2, :x3]), nothing]],
                     fe_rows = ["Exporter-Year FE" => :et, "Pair FE" => :pair],
                     stats = [:N, :N_clust, :r2_p],
                     nogaps = true,
                     io = io)
        txt = String(take!(io))
        @test occursin("Policy × Post (18–21)", txt)
        @test occursin("omitted", txt)
        @test occursin("Yes", txt) && occursin("No", txt)
        # _cons is placed at the end of coef_rows (matching Stata esttab)
        @test tbl.coef_rows[end].varname == "_cons"

        # keep / drop / order / noconstant / leading_zero / plus_sign / wide / eform
        tk = esttab([m2]; keep = [r"^x[13]$"], order = [:x3, :x1], noconstant = true, print_output = false)
        @test [r.varname for r in tk.coef_rows] == ["x3", "x1"]

        io2 = IOBuffer()
        esttab([m2]; leading_zero = false, plus_sign = true, layout = :wide, brackets = :square, aux = :z, io = io2)
        t2 = String(take!(io2))
        @test occursin("+.4603***", t2) && occursin("[23.85]", t2)

        te = esttab([m2, m2]; eform = [false, true], print_output = false)
        @test te.coef_rows[1].cells[2].b ≈ exp(m2.coef[1]) atol = 1e-12

        # Multi-panel across all formats
        dir = mktempdir()
        ta = esttab([m1, m2]; panel_label = "Panel A", mtitles = ["2-way", "3-way"], print_output = false)
        tb = esttab([m2]; panel_label = "Panel B", mtitles = ["3-way"], keep = [:x1, :x3], print_output = false)
        for ext in ("txt", "tsv", "csv", "tex", "rtf", "html", "md")
            pp = joinpath(dir, "p.$ext")
            out = esttab_panels([ta, tb]; title = "Multi", notes = ["Note."], using_file = pp, booktabs = (ext == "tex"))
            @test isfile(pp) && occursin("Panel A", out) && occursin("Panel B", out)
        end
    end
end

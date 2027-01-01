# Stata `esttab` (v2.0.6, Ben Jann) compatible output backends
# Every backend mirrors Stata 19's real `esttab` output structure byte-for-byte
# so downstream scripts/tools (Overleaf, Word, Excel, R, Python) consume Julia
# outputs interchangeably with Stata.

function _render_table(tbl::RegTable, fmt::Symbol;
                       fragment::Bool = false, page::Bool = false,
                       csv_mode::Symbol = :formatted)::String
    if fmt == :fixed
        return render_fixed(tbl)
    elseif fmt == :tab
        return render_delim(tbl; delim = "\t", is_csv = false)
    elseif fmt == :csv
        return render_csv(tbl; delim = ",", mode = csv_mode)
    elseif fmt == :scsv
        return render_csv(tbl; delim = ";", mode = csv_mode)
    elseif fmt == :tex
        return render_tex(tbl; booktabs = false, fragment = fragment, page = page)
    elseif fmt == :booktabs
        return render_tex(tbl; booktabs = true, fragment = fragment, page = page)
    elseif fmt == :rtf
        return render_rtf(tbl; fragment = fragment)
    elseif fmt == :html
        return render_html(tbl; fragment = fragment, page = page)
    elseif fmt == :md
        return render_md(tbl)
    else
        error("unsupported esttab backend: :$fmt")
    end
end

function _render_panels(panels::AbstractVector{RegTable}, fmt::Symbol;
                        title::String = "", notes::Vector{String} = String[],
                        fragment::Bool = false, page::Bool = false,
                        csv_mode::Symbol = :formatted)::String
    if fmt == :fixed
        return render_panels_fixed(panels; title = title, notes = notes)
    elseif fmt == :tab
        return render_panels_delim(panels; delim = "\t", is_csv = false, title = title, notes = notes)
    elseif fmt == :csv
        return render_panels_csv(panels; delim = ",", title = title, notes = notes, mode = csv_mode)
    elseif fmt == :scsv
        return render_panels_csv(panels; delim = ";", title = title, notes = notes, mode = csv_mode)
    elseif fmt == :tex
        return render_panels_tex(panels; booktabs = false, title = title, notes = notes, fragment = fragment, page = page)
    elseif fmt == :booktabs
        return render_panels_tex(panels; booktabs = true, title = title, notes = notes, fragment = fragment, page = page)
    elseif fmt == :rtf
        return render_panels_rtf(panels; title = title, notes = notes, fragment = fragment)
    elseif fmt == :html
        return render_panels_html(panels; title = title, notes = notes, fragment = fragment, page = page)
    elseif fmt == :md
        return render_panels_md(panels; title = title, notes = notes)
    else
        error("unsupported esttab backend: :$fmt")
    end
end

# Format threshold number cleanly like Stata esttab (0.05, 0.01, 0.001)
function _fmt_thr(x::Float64)::String
    s = @sprintf("%.6f", x)
    s = rstrip(s, '0')
    endswith(s, '.') && (s *= "0")
    return s
end

# Build note lines for plain text / tab / csv
function _note_lines_plain(tbl::RegTable)::Vector{String}
    lines = String[]
    !isempty(tbl.auto_note_text) && push!(lines, tbl.auto_note_text)
    append!(lines, tbl.notes)
    if tbl.show_starlegend && !isempty(tbl.starlevels)
        push!(lines, join(["$sym p<$(_fmt_thr(thr))" for (sym, thr) in tbl.starlevels], ", "))
    end
    return lines
end

# Header row texts (number row, depvar/mtitle row)
function _header_rows(tbl::RegTable)
    ncols = length(tbl.mtitles)
    rows = Vector{Tuple{Symbol, Vector{String}}}()
    if tbl.numbers
        push!(rows, (:numbers, ["($ci)" for ci in 1:ncols]))
    end
    if tbl.show_depvars
        push!(rows, (:depvars, copy(tbl.depvars)))
    end
    # Only add a separate mtitles row if it differs from depvars or show_depvars is false
    if !tbl.show_depvars || tbl.mtitles != tbl.depvars
        push!(rows, (:mtitles, copy(tbl.mtitles)))
    end
    if tbl.plain && tbl.aux != :none
        clbl = tbl.aux == :se ? "b/se" : "b/$(tbl.aux)"
        push!(rows, (:collabels, fill(clbl, ncols)))
    end
    return rows
end

# Stat label formatting per Stata mode
function _stat_label_tex(st::StatRow)::String
    if st.key == :N
        return "\\(N\\)"
    elseif st.key in (:r2_p, :pr2, :pseudo_r2) && st.label == "pseudo R-sq"
        return "pseudo \\(R^{2}\\)"
    elseif st.key in (:r2_p, :pr2, :pseudo_r2) && st.label == "Pseudo R-squared"
        return "Pseudo \\(R^{2}\\)"
    elseif st.key == :r2 && st.label == "R-sq"
        return "\\(R^{2}\\)"
    elseif st.key in (:ar2, :r2_a) && st.label == "adj. R-sq"
        return "adj. \\(R^{2}\\)"
    elseif st.key == :r2_within && st.label == "within R-sq"
        return "within \\(R^{2}\\)"
    elseif st.key == :r2_a_within && st.label == "adj. within R-sq"
        return "adj. within \\(R^{2}\\)"
    elseif st.key == :aic
        return "\\textit{AIC}"
    elseif st.key == :bic
        return "\\textit{BIC}"
    else
        return _tex_escape(st.label)
    end
end

function _stat_label_rtf(st::StatRow)::String
    if st.key == :N
        return "{\\i N}"
    elseif st.key in (:r2_p, :pr2, :pseudo_r2) && st.label == "pseudo R-sq"
        return "pseudo {\\i R}{\\super 2}"
    elseif st.key in (:r2_p, :pr2, :pseudo_r2) && st.label == "Pseudo R-squared"
        return "Pseudo {\\i R}{\\super 2}"
    elseif st.key == :r2 && st.label == "R-sq"
        return "{\\i R}{\\super 2}"
    elseif st.key in (:ar2, :r2_a) && st.label == "adj. R-sq"
        return "adj. {\\i R}{\\super 2}"
    elseif st.key == :r2_within && st.label == "within R-sq"
        return "within {\\i R}{\\super 2}"
    elseif st.key == :r2_a_within && st.label == "adj. within R-sq"
        return "adj. within {\\i R}{\\super 2}"
    elseif st.key == :aic
        return "{\\i AIC}"
    elseif st.key == :bic
        return "{\\i BIC}"
    else
        return _rtf_escape(st.label)
    end
end

function _stat_label_html(st::StatRow)::String
    if st.key == :N
        return "<i>N</i>"
    elseif st.key in (:r2_p, :pr2, :pseudo_r2) && st.label == "pseudo R-sq"
        return "pseudo <i>R</i><sup>2</sup>"
    elseif st.key in (:r2_p, :pr2, :pseudo_r2) && st.label == "Pseudo R-squared"
        return "Pseudo <i>R</i><sup>2</sup>"
    elseif st.key == :r2 && st.label == "R-sq"
        return "<i>R</i><sup>2</sup>"
    elseif st.key in (:ar2, :r2_a) && st.label == "adj. R-sq"
        return "adj. <i>R</i><sup>2</sup>"
    elseif st.key == :r2_within && st.label == "within R-sq"
        return "within <i>R</i><sup>2</sup>"
    elseif st.key == :r2_a_within && st.label == "adj. within R-sq"
        return "adj. within <i>R</i><sup>2</sup>"
    elseif st.key == :aic
        return "<i>AIC</i>"
    elseif st.key == :bic
        return "<i>BIC</i>"
    else
        return _html_escape(st.label)
    end
end

# Plain-cell text helper (b + stars, aux) respecting layout
@inline function _plain_cell_pair(num_str::String, star_str::String, aux_str::String, layout::Symbol)
    m = num_str * star_str
    if layout == :wide
        return isempty(aux_str) ? (m, "") : (m * " " * aux_str, "")
    else
        return m, aux_str
    end
end

# ==========================================================================
# 1. FIXED-WIDTH CONSOLE (:fixed / :text) — matches Stata `esttab, fixed`
# ==========================================================================
function _fixed_format_coef(num_str::String, star_str::String, mwidth::Int, star_pad::Int)::String
    # Right-align numeric part leaving fixed width for stars (matches Stata ref_fixed.txt!)
    num_w = max(mwidth - star_pad, dispwidth(num_str))
    return rpad_disp(lpad_disp(num_str, num_w) * star_str, num_w + star_pad)
end

function _fixed_format_aux(aux_str::String, mwidth::Int, star_pad::Int)::String
    num_w = max(mwidth - star_pad, dispwidth(aux_str))
    return rpad_disp(lpad_disp(aux_str, num_w), num_w + star_pad)
end

function render_fixed(tbl::RegTable; include_title::Bool = true, include_notes::Bool = true)::String
    ncols = length(tbl.mtitles)
    max_star = tbl.star && !isempty(tbl.starlevels) ? maximum(length(p.first) for p in tbl.starlevels) : 0
    star_pad = max_star

    # Stata esttab varwidth: 12 (or 20 with label), expanded if any label is longer
    lbl_w = tbl.label_mode ? 20 : 12
    for r in tbl.coef_rows;       lbl_w = max(lbl_w, dispwidth(r.label)); end
    for r in tbl.extra_rows;      lbl_w = max(lbl_w, dispwidth(r.label)); end
    for (l, _) in tbl.fe_rows;    lbl_w = max(lbl_w, dispwidth(l)); end
    for st in tbl.stat_rows;      lbl_w = max(lbl_w, dispwidth(st.label)); end

    # Stata esttab modelwidth: 12 + star_pad (15 with ***)
    mwidth = 12 + star_pad
    for ci in 1:ncols
        for (_, vals) in _header_rows(tbl)
            mwidth = max(mwidth, dispwidth(vals[ci]) + star_pad)
        end
        for r in tbl.coef_rows
            c = r.cells[ci]
            !c.present && continue
            if tbl.layout == :wide
                m, _ = _plain_cell_pair(c.num_str, c.star_str, c.aux_str, :wide)
                mwidth = max(mwidth, dispwidth(m))
            else
                mwidth = max(mwidth, dispwidth(c.num_str) + star_pad, dispwidth(c.aux_str) + star_pad)
            end
        end
        for r in tbl.extra_rows
            if tbl.layout == :wide
                m, _ = _plain_cell_pair(r.main_nums[ci], r.main_stars[ci], r.aux_cells[ci], :wide)
                mwidth = max(mwidth, dispwidth(m))
            else
                mwidth = max(mwidth, dispwidth(r.main_nums[ci]) + star_pad, dispwidth(r.aux_cells[ci]) + star_pad)
            end
        end
        for st in tbl.stat_rows
            mwidth = max(mwidth, dispwidth(st.vals[ci]) + star_pad)
        end
    end

    sep = " "
    total_w = lbl_w + ncols * (1 + mwidth)
    rule = "-"^total_w
    buf = IOBuffer()

    if include_title && !isempty(tbl.title)
        println(buf, tbl.title)
    end
    if !isempty(tbl.panel_label)
        println(buf, tbl.panel_label)
    end
    println(buf, rule)

    # mgroups row (optional)
    if !isempty(tbl.mgroups)
        print(buf, rpad_disp("", lbl_w))
        ci = 1
        while ci <= ncols
            matched = nothing
            for g in tbl.mgroups
                if first(g[2]) == ci; matched = g; break; end
            end
            if matched !== nothing
                glbl, rng = matched
                sw = length(rng) * mwidth + (length(rng) - 1)
                print(buf, sep, cpad_disp(glbl, sw))
                ci = last(rng) + 1
            else
                print(buf, sep, " "^mwidth)
                ci += 1
            end
        end
        println(buf)
    end

    for (_, vals) in _header_rows(tbl)
        print(buf, rpad_disp("", lbl_w))
        for ci in 1:ncols
            print(buf, sep, _fixed_format_aux(vals[ci], mwidth, star_pad))
        end
        println(buf)
    end
    println(buf, rule)

    for (ri, r) in enumerate(tbl.coef_rows)
        print(buf, rpad_disp(r.label, lbl_w))
        any_aux = false
        aux_buf = IOBuffer()
        print(aux_buf, rpad_disp("", lbl_w))
        for ci in 1:ncols
            c = r.cells[ci]
            if !c.present
                print(buf, sep, " "^mwidth)
                print(aux_buf, sep, " "^mwidth)
            elseif tbl.layout == :wide
                m, _ = _plain_cell_pair(c.num_str, c.star_str, c.aux_str, :wide)
                print(buf, sep, lpad_disp(m, mwidth))
            else
                print(buf, sep, _fixed_format_coef(c.num_str, c.star_str, mwidth, star_pad))
                print(aux_buf, sep, _fixed_format_aux(c.aux_str, mwidth, star_pad))
                !isempty(c.aux_str) && (any_aux = true)
            end
        end
        println(buf)
        if tbl.layout == :stacked && any_aux
            println(buf, String(take!(aux_buf)))
        end
        if tbl.gaps && ri < length(tbl.coef_rows)
            println(buf)
        end
    end

    if !isempty(tbl.extra_rows)
        println(buf, rule)
        for (ri, r) in enumerate(tbl.extra_rows)
            print(buf, rpad_disp(r.label, lbl_w))
            aux_buf = IOBuffer()
            print(aux_buf, rpad_disp("", lbl_w))
            any_aux = false
            for ci in 1:ncols
                if tbl.layout == :wide
                    m, _ = _plain_cell_pair(r.main_nums[ci], r.main_stars[ci], r.aux_cells[ci], :wide)
                    print(buf, sep, lpad_disp(m, mwidth))
                else
                    print(buf, sep, _fixed_format_coef(r.main_nums[ci], r.main_stars[ci], mwidth, star_pad))
                    print(aux_buf, sep, _fixed_format_aux(r.aux_cells[ci], mwidth, star_pad))
                    !isempty(r.aux_cells[ci]) && (any_aux = true)
                end
            end
            println(buf)
            if tbl.layout == :stacked && any_aux
                println(buf, String(take!(aux_buf)))
            end
            if tbl.gaps && ri < length(tbl.extra_rows)
                println(buf)
            end
        end
    end

    if !isempty(tbl.fe_rows)
        println(buf, rule)
        for (lbl, vals) in tbl.fe_rows
            print(buf, rpad_disp(lbl, lbl_w))
            for ci in 1:ncols
                print(buf, sep, _fixed_format_aux(vals[ci], mwidth, star_pad))
            end
            println(buf)
        end
    end

    if !isempty(tbl.stat_rows)
        println(buf, rule)
        for st in tbl.stat_rows
            print(buf, rpad_disp(st.label, lbl_w))
            for ci in 1:ncols
                print(buf, sep, _fixed_format_aux(st.vals[ci], mwidth, star_pad))
            end
            println(buf)
        end
    end
    println(buf, rule)

    if include_notes
        for n in _note_lines_plain(tbl)
            println(buf, n)
        end
    end
    return String(take!(buf))
end

function render_panels_fixed(panels::AbstractVector{RegTable};
                             title::String = "", notes::Vector{String} = String[])::String
    buf = IOBuffer()
    !isempty(title) && println(buf, title)
    for (pi, p) in enumerate(panels)
        print(buf, render_fixed(p; include_title = false, include_notes = false))
        pi < length(panels) && println(buf)
    end
    for n in notes
        println(buf, n)
    end
    return String(take!(buf))
end

# ==========================================================================
# 2. DELIMITED: TAB (:tab) & CSV (:csv / :scsv) — matches Stata `esttab`
# ==========================================================================
function _csv_cell(s::AbstractString; plain::Bool, is_csv::Bool)::String
    str = String(s)
    !is_csv && return str
    esc = replace(str, "\"" => "\"\"")
    return plain ? "\"" * esc * "\"" : "=\"" * esc * "\""
end

function render_delim(tbl::RegTable; delim::String = "\t", is_csv::Bool = false,
                      include_title::Bool = true, include_notes::Bool = true)::String
    ncols = length(tbl.mtitles)
    plain = tbl.plain
    c(s) = _csv_cell(s; plain = plain, is_csv = is_csv)
    buf = IOBuffer()

    if include_title && !isempty(tbl.title)
        println(buf, c(tbl.title))
    end
    if !isempty(tbl.panel_label)
        println(buf, c(tbl.panel_label))
    end
    if !plain
        println(buf)
    end

    if !isempty(tbl.mgroups)
        cells = fill("", ncols + 1)
        for (glbl, rng) in tbl.mgroups
            cells[first(rng) + 1] = glbl
        end
        println(buf, join(c.(cells), delim))
    end

    for (_, vals) in _header_rows(tbl)
        println(buf, join(vcat([c("")], [c(v) for v in vals]), delim))
    end
    tbl.gaps && println(buf)

    for (ri, r) in enumerate(tbl.coef_rows)
        mvec = String[c(r.label)]
        avec = String[c("")]
        any_aux = false
        for ci in 1:ncols
            cell = r.cells[ci]
            if !cell.present
                push!(mvec, c("")); push!(avec, c(""))
            else
                m, a = _plain_cell_pair(cell.num_str, cell.star_str, cell.aux_str, tbl.layout)
                push!(mvec, c(m)); push!(avec, c(a))
                !isempty(a) && (any_aux = true)
            end
        end
        println(buf, join(mvec, delim))
        if tbl.layout == :stacked && any_aux
            println(buf, join(avec, delim))
        end
        if tbl.gaps && ri < length(tbl.coef_rows)
            println(buf)
        end
    end

    if !isempty(tbl.extra_rows)
        tbl.gaps && println(buf)
        for (ri, r) in enumerate(tbl.extra_rows)
            mvec = String[c(r.label)]
            avec = String[c("")]
            any_aux = false
            for ci in 1:ncols
                m, a = _plain_cell_pair(r.main_nums[ci], r.main_stars[ci], r.aux_cells[ci], tbl.layout)
                push!(mvec, c(m)); push!(avec, c(a))
                !isempty(a) && (any_aux = true)
            end
            println(buf, join(mvec, delim))
            if tbl.layout == :stacked && any_aux
                println(buf, join(avec, delim))
            end
            if tbl.gaps && ri < length(tbl.extra_rows)
                println(buf)
            end
        end
    end

    if !isempty(tbl.fe_rows)
        tbl.gaps && println(buf)
        for (lbl, vals) in tbl.fe_rows
            println(buf, join(vcat([c(lbl)], [c(v) for v in vals]), delim))
        end
    end

    if !isempty(tbl.stat_rows)
        tbl.gaps && println(buf)
        for st in tbl.stat_rows
            println(buf, join(vcat([c(st.label)], [c(v) for v in st.vals]), delim))
        end
    end

    if include_notes
        nlines = _note_lines_plain(tbl)
        if !isempty(nlines)
            !plain && println(buf)
            for n in nlines
                println(buf, c(n))
            end
        end
    end
    return String(take!(buf))
end

function _tidy_csv_escape(s::AbstractString, delim::String)::String
    str = String(s)
    if occursin(delim, str) || occursin('"', str) || occursin('\n', str)
        return "\"" * replace(str, "\"" => "\"\"") * "\""
    end
    return str
end

function render_csv(tbl::RegTable; delim::String = ",", mode::Symbol = :formatted)::String
    if mode == :numeric
        buf = IOBuffer()
        hdr = ["model_idx","model_title","depvar","variable","label","b","se","z","p","omitted","N","N_clust","r2_p","ll","deviance"]
        println(buf, join(hdr, delim))
        for nr in tbl.numeric_rows
            row = [
                string(nr.model_idx), _tidy_csv_escape(nr.model_title, delim), _tidy_csv_escape(nr.depvar, delim),
                _tidy_csv_escape(nr.varname, delim), _tidy_csv_escape(nr.label, delim),
                isfinite(nr.b) ? string(nr.b) : "",
                isfinite(nr.se) ? string(nr.se) : "",
                isfinite(nr.z) ? string(nr.z) : "",
                isfinite(nr.p) ? string(nr.p) : "",
                string(nr.omitted),
                isfinite(nr.nobs) ? string(nr.nobs) : "",
                isfinite(nr.n_clust) ? string(nr.n_clust) : "",
                isfinite(nr.r2_p) ? string(nr.r2_p) : "",
                isfinite(nr.ll) ? string(nr.ll) : "",
                isfinite(nr.deviance) ? string(nr.deviance) : "",
            ]
            println(buf, join(row, delim))
        end
        return String(take!(buf))
    end
    return render_delim(tbl; delim = delim, is_csv = true)
end

function render_panels_delim(panels::AbstractVector{RegTable}; delim::String = "\t",
                             is_csv::Bool = false, title::String = "",
                             notes::Vector{String} = String[])::String
    buf = IOBuffer()
    plain = all(p -> p.plain, panels)
    c(s) = _csv_cell(s; plain = plain, is_csv = is_csv)
    !isempty(title) && println(buf, c(title))
    for (pi, p) in enumerate(panels)
        print(buf, render_delim(p; delim = delim, is_csv = is_csv, include_title = false, include_notes = false))
        pi < length(panels) && println(buf)
    end
    for n in notes
        println(buf, c(n))
    end
    return String(take!(buf))
end

function render_panels_csv(panels::AbstractVector{RegTable}; delim::String = ",",
                           title::String = "", notes::Vector{String} = String[],
                           mode::Symbol = :formatted)::String
    if mode == :numeric
        buf = IOBuffer()
        hdr = ["panel","model_idx","model_title","depvar","variable","label","b","se","z","p","omitted","N","N_clust","r2_p","ll","deviance"]
        println(buf, join(hdr, delim))
        for p in panels
            for nr in p.numeric_rows
                row = [
                    _tidy_csv_escape(p.panel_label, delim),
                    string(nr.model_idx), _tidy_csv_escape(nr.model_title, delim), _tidy_csv_escape(nr.depvar, delim),
                    _tidy_csv_escape(nr.varname, delim), _tidy_csv_escape(nr.label, delim),
                    isfinite(nr.b) ? string(nr.b) : "",
                    isfinite(nr.se) ? string(nr.se) : "",
                    isfinite(nr.z) ? string(nr.z) : "",
                    isfinite(nr.p) ? string(nr.p) : "",
                    string(nr.omitted),
                    isfinite(nr.nobs) ? string(nr.nobs) : "",
                    isfinite(nr.n_clust) ? string(nr.n_clust) : "",
                    isfinite(nr.r2_p) ? string(nr.r2_p) : "",
                    isfinite(nr.ll) ? string(nr.ll) : "",
                    isfinite(nr.deviance) ? string(nr.deviance) : "",
                ]
                println(buf, join(row, delim))
            end
        end
        return String(take!(buf))
    end
    return render_panels_delim(panels; delim = delim, is_csv = true, title = title, notes = notes)
end

# ==========================================================================
# 3. LATEX (:tex and :booktabs) — matches Stata `esttab, tex / booktabs`
# ==========================================================================
function _tex_escape(s::AbstractString)::String
    return replace(String(s),
        "\\" => "\\textbackslash{}",
        "&"  => "\\&",
        "%"  => "\\%",
        "\$" => "\\\$",
        "#"  => "\\#",
        "_"  => "\\_",
        "{"  => "\\{",
        "}"  => "\\}",
        "~"  => "\\textasciitilde{}",
        "^"  => "\\textasciicircum{}",
        "×"  => "\$\\times\$",
        "–"  => "--",
        "—"  => "---",
    )
end

function _tex_coef_cell(num_str::String, star_str::String, aux_str::String, layout::Symbol)::Tuple{String, String}
    m = _tex_escape(num_str) * (isempty(star_str) ? "" : "\\sym{$star_str}")
    if layout == :wide
        return isempty(aux_str) ? (m, "") : (m * " " * _tex_escape(aux_str), "")
    else
        return m, _tex_escape(aux_str)
    end
end

function _tex_write_header!(buf::IOBuffer, tbl::RegTable, ncols::Int, booktabs::Bool)
    lbl_w = 12
    if !isempty(tbl.mgroups)
        print(buf, rpad_disp("", lbl_w))
        cmid = String[]
        ci = 1
        while ci <= ncols
            matched = nothing
            for g in tbl.mgroups
                if first(g[2]) == ci; matched = g; break; end
            end
            if matched !== nothing
                glbl, rng = matched
                span = length(rng)
                print(buf, "&\\multicolumn{$span}{c}{", _tex_escape(glbl), "}")
                if booktabs
                    push!(cmid, "\\cmidrule(lr){$(first(rng) + 1)-$(last(rng) + 1)}")
                else
                    push!(cmid, "\\cline{$(first(rng) + 1)-$(last(rng) + 1)}")
                end
                ci = last(rng) + 1
            else
                print(buf, "&")
                ci += 1
            end
        end
        println(buf, "\\\\")
        println(buf, join(cmid, " "))
    end
    for (_, vals) in _header_rows(tbl)
        print(buf, rpad_disp("", lbl_w))
        for v in vals
            print(buf, "&\\multicolumn{1}{c}{", _tex_escape(v), "}")
        end
        println(buf, "\\\\")
    end
end

function _tex_write_body!(buf::IOBuffer, tbl::RegTable, ncols::Int, booktabs::Bool)
    lbl_w = tbl.label_mode ? 20 : 12
    cw = 20
    midrule = booktabs ? "\\midrule" : "\\hline"
    gapline = booktabs ? "\\addlinespace" : "[1em]"

    for (ri, r) in enumerate(tbl.coef_rows)
        pairs = [r.cells[ci].present ? _tex_coef_cell(r.cells[ci].num_str, r.cells[ci].star_str, r.cells[ci].aux_str, tbl.layout) : ("", "")
                 for ci in 1:ncols]
        print(buf, rpad_disp(_tex_escape(r.label), lbl_w))
        for (m, _) in pairs
            print(buf, "&", isempty(m) ? " "^cw : lpad_disp(m, cw))
        end
        println(buf, "\\\\")
        if tbl.layout == :stacked && any(p -> !isempty(p[2]), pairs)
            print(buf, rpad_disp("", lbl_w))
            for (_, a) in pairs
                print(buf, "&", isempty(a) ? " "^cw : cpad_disp(a, cw))
            end
            println(buf, "\\\\")
        end
        if tbl.gaps && ri < length(tbl.coef_rows)
            println(buf, gapline)
        end
    end

    if !isempty(tbl.extra_rows)
        println(buf, midrule)
        for (ri, r) in enumerate(tbl.extra_rows)
            pairs = [_tex_coef_cell(r.main_nums[ci], r.main_stars[ci], r.aux_cells[ci], tbl.layout) for ci in 1:ncols]
            print(buf, rpad_disp(_tex_escape(r.label), lbl_w))
            for (m, _) in pairs
                print(buf, "&", isempty(m) ? " "^cw : lpad_disp(m, cw))
            end
            println(buf, "\\\\")
            if tbl.layout == :stacked && any(p -> !isempty(p[2]), pairs)
                print(buf, rpad_disp("", lbl_w))
                for (_, a) in pairs
                    print(buf, "&", isempty(a) ? " "^cw : cpad_disp(a, cw))
                end
                println(buf, "\\\\")
            end
            if tbl.gaps && ri < length(tbl.extra_rows)
                println(buf, gapline)
            end
        end
    end

    if !isempty(tbl.fe_rows)
        println(buf, midrule)
        for (lbl, vals) in tbl.fe_rows
            print(buf, rpad_disp(_tex_escape(lbl), lbl_w))
            for v in vals
                print(buf, "&", cpad_disp(_tex_escape(v), cw))
            end
            println(buf, "\\\\")
        end
    end

    if !isempty(tbl.stat_rows)
        println(buf, midrule)
        for st in tbl.stat_rows
            print(buf, rpad_disp(_stat_label_tex(st), lbl_w))
            for v in st.vals
                print(buf, "&", cpad_disp(_tex_escape(v), cw))
            end
            println(buf, "\\\\")
        end
    end
end

function _tex_note_lines(tbl::RegTable)::Vector{String}
    lines = String[]
    !isempty(tbl.auto_note_text) && push!(lines, _tex_escape(tbl.auto_note_text))
    for n in tbl.notes
        push!(lines, _tex_escape(n))
    end
    if tbl.show_starlegend && !isempty(tbl.starlevels)
        parts = ["\\sym{$sym} \\(p<$(_fmt_thr(thr))\\)" for (sym, thr) in tbl.starlevels]
        push!(lines, join(parts, ", "))
    end
    return lines
end

function render_tex(tbl::RegTable; booktabs::Bool = false, fragment::Bool = false, page::Bool = false)::String
    ncols = length(tbl.mtitles)
    span = ncols + 1
    toprule = booktabs ? "\\toprule" : "\\hline\\hline"
    midrule = booktabs ? "\\midrule" : "\\hline"
    bottomrule = booktabs ? "\\bottomrule" : "\\hline\\hline"
    buf = IOBuffer()

    if fragment
        _tex_write_header!(buf, tbl, ncols, booktabs)
        println(buf, midrule)
        if !isempty(tbl.panel_label)
            println(buf, "\\multicolumn{$span}{l}{\\textit{", _tex_escape(tbl.panel_label), "}}\\\\")
        end
        _tex_write_body!(buf, tbl, ncols, booktabs)
        return String(take!(buf))
    end

    if page
        println(buf, "\\documentclass{article}")
        booktabs && println(buf, "\\usepackage{booktabs}")
        println(buf, "\\begin{document}")
    end
    if !isempty(tbl.title)
        println(buf, "\\begin{table}[htbp]\\centering")
        tbl.star && println(buf, "\\def\\sym#1{\\ifmmode^{#1}\\else\\(^{#1}\\)\\fi}")
        println(buf, "\\caption{", _tex_escape(tbl.title), "}")
    elseif tbl.star
        println(buf, "{")
        println(buf, "\\def\\sym#1{\\ifmmode^{#1}\\else\\(^{#1}\\)\\fi}")
    end
    println(buf, "\\begin{tabular}{l*{$ncols}{c}}")
    println(buf, toprule)
    _tex_write_header!(buf, tbl, ncols, booktabs)
    println(buf, midrule)
    if !isempty(tbl.panel_label)
        println(buf, "\\multicolumn{$span}{l}{\\textit{", _tex_escape(tbl.panel_label), "}}\\\\")
    end
    _tex_write_body!(buf, tbl, ncols, booktabs)
    println(buf, bottomrule)
    for n in _tex_note_lines(tbl)
        println(buf, "\\multicolumn{$span}{l}{\\footnotesize $n}\\\\")
    end
    println(buf, "\\end{tabular}")
    if !isempty(tbl.title)
        println(buf, "\\end{table}")
    elseif tbl.star
        println(buf, "}")
    end
    page && println(buf, "\\end{document}")
    return String(take!(buf))
end

function render_panels_tex(panels::AbstractVector{RegTable}; booktabs::Bool = false,
                           title::String = "", notes::Vector{String} = String[],
                           fragment::Bool = false, page::Bool = false)::String
    ncols = maximum(length(p.mtitles) for p in panels)
    span = ncols + 1
    any_star = any(p -> p.star, panels)
    toprule = booktabs ? "\\toprule" : "\\hline\\hline"
    midrule = booktabs ? "\\midrule" : "\\hline"
    bottomrule = booktabs ? "\\bottomrule" : "\\hline\\hline"
    buf = IOBuffer()

    if !fragment
        if page
            println(buf, "\\documentclass{article}")
            booktabs && println(buf, "\\usepackage{booktabs}")
            println(buf, "\\begin{document}")
        end
        if !isempty(title)
            println(buf, "\\begin{table}[htbp]\\centering")
            any_star && println(buf, "\\def\\sym#1{\\ifmmode^{#1}\\else\\(^{#1}\\)\\fi}")
            println(buf, "\\caption{", _tex_escape(title), "}")
        elseif any_star
            println(buf, "{")
            println(buf, "\\def\\sym#1{\\ifmmode^{#1}\\else\\(^{#1}\\)\\fi}")
        end
        println(buf, "\\begin{tabular}{l*{$ncols}{c}}")
        println(buf, toprule)
    end
    for (pi, p) in enumerate(panels)
        pc = length(p.mtitles)
        _tex_write_header!(buf, p, pc, booktabs)
        println(buf, midrule)
        if !isempty(p.panel_label)
            println(buf, "\\multicolumn{$span}{l}{\\textit{", _tex_escape(p.panel_label), "}}\\\\")
        end
        _tex_write_body!(buf, p, pc, booktabs)
        pi < length(panels) && println(buf, midrule)
    end
    if !fragment
        println(buf, bottomrule)
        for n in notes
            println(buf, "\\multicolumn{$span}{l}{\\footnotesize ", _tex_escape(n), "}\\\\")
        end
        println(buf, "\\end{tabular}")
        if !isempty(title)
            println(buf, "\\end{table}")
        elseif any_star
            println(buf, "}")
        end
        page && println(buf, "\\end{document}")
    end
    return String(take!(buf))
end

# ==========================================================================
# 4. RTF / MICROSOFT WORD (:rtf) — matches Stata `esttab, rtf`
# ==========================================================================
function _rtf_escape(s::AbstractString)::String
    buf = IOBuffer()
    for ch in s
        cp = UInt32(ch)
        if ch == '\\' || ch == '{' || ch == '}'
            write(buf, '\\', ch)
        elseif cp < 0x80
            write(buf, ch)
        elseif cp <= 0x7FFF
            write(buf, "\\u", string(Int(cp)), "?")
        else
            val = cp - 0x10000
            hi = Int32(0xD800 + (val >> 10))
            lo = Int32(0xDC00 + (val & 0x3FF))
            write(buf, "\\u", string(hi > 32767 ? hi - 65536 : hi), "?\\u",
                       string(lo > 32767 ? lo - 65536 : lo), "?")
        end
    end
    return String(take!(buf))
end

function _rtf_rowdef(cellxs::Vector{Int}; top::Bool = false, bottom::Bool = false,
                     merges::Vector{Symbol} = fill(:none, length(cellxs)))::String
    buf = IOBuffer()
    write(buf, "\\trowd\\trgaph108\\trleft-108")
    for (cx, mg) in zip(cellxs, merges)
        mg == :first && write(buf, "\\clmgf")
        mg == :cont  && write(buf, "\\clmrg")
        top && write(buf, "\\clbrdrt\\brdrw10\\brdrs")
        bottom && write(buf, "\\clbrdrb\\brdrw10\\brdrs")
        write(buf, "\\cellx", string(cx))
    end
    return String(take!(buf))
end

function _rtf_empty_row(cellxs::Vector{Int})::String
    buf = IOBuffer()
    write(buf, "{", _rtf_rowdef(cellxs))
    for _ in cellxs
        write(buf, "\\pard\\intbl\\ql\\cell")
    end
    write(buf, "\\row}")
    return String(take!(buf))
end

function _rtf_coef_cell(num_str::String, star_str::String, aux_str::String, layout::Symbol)::Tuple{String, String}
    m = _rtf_escape(num_str) * (isempty(star_str) ? "" : "{\\super $star_str}")
    if layout == :wide
        return isempty(aux_str) ? (m, "") : (m * " " * _rtf_escape(aux_str), "")
    else
        return m, _rtf_escape(aux_str)
    end
end

function _rtf_cellxs(ncols::Int, label_mode::Bool)::Vector{Int}
    # Stata esttab widths in twips: varwidth=12 -> 1548 (20 -> 2556), modelwidth=12 -> 2016 each
    vw = label_mode ? 2556 : 1548
    mw = 2016
    xs = Vector{Int}(undef, ncols + 1)
    xs[1] = vw
    for ci in 1:ncols
        xs[ci + 1] = vw + ci * mw
    end
    return xs
end

function _rtf_write_panel!(buf::IOBuffer, tbl::RegTable, cellxs::Vector{Int})
    ncols = length(tbl.mtitles)
    if !isempty(tbl.panel_label)
        println(buf, "{\\pard\\keepn\\ql {\\b\\i ", _rtf_escape(tbl.panel_label), "}\\par}")
    end

    header_top = true
    if !isempty(tbl.mgroups)
        merges = fill(:none, ncols + 1)
        gtexts = fill("", ncols + 1)
        for (glbl, rng) in tbl.mgroups
            if length(rng) > 1
                merges[first(rng) + 1] = :first
                for ci in (first(rng) + 1):last(rng); merges[ci + 1] = :cont; end
            end
            gtexts[first(rng) + 1] = _rtf_escape(glbl)
        end
        print(buf, "{", _rtf_rowdef(cellxs; top = true, bottom = true, merges = merges))
        print(buf, "\\pard\\intbl\\ql {}\\cell")
        for ci in 1:ncols
            print(buf, " \\pard\\intbl\\qc {", gtexts[ci + 1], "}\\cell")
        end
        println(buf, "\\row}")
        header_top = false
    end

    for (hi, (_, vals)) in enumerate(_header_rows(tbl))
        print(buf, "{", _rtf_rowdef(cellxs; top = (header_top && hi == 1)))
        print(buf, "\\pard\\intbl\\ql {}\\cell")
        for v in vals
            print(buf, " \\pard\\intbl\\qc {", _rtf_escape(v), "}\\cell")
        end
        println(buf, "\\row}")
    end

    has_extra = !isempty(tbl.extra_rows)
    has_fe = !isempty(tbl.fe_rows)
    has_st = !isempty(tbl.stat_rows)

    for (ri, r) in enumerate(tbl.coef_rows)
        pairs = [r.cells[ci].present ? _rtf_coef_cell(r.cells[ci].num_str, r.cells[ci].star_str, r.cells[ci].aux_str, tbl.layout) : ("", "")
                 for ci in 1:ncols]
        has_aux = (tbl.layout == :stacked) && any(p -> !isempty(p[2]), pairs)
        is_last = (ri == length(tbl.coef_rows))
        print(buf, "{", _rtf_rowdef(cellxs; top = (ri == 1), bottom = (is_last && !has_aux && !has_extra && !has_fe && !has_st)))
        print(buf, "\\pard\\intbl\\ql {", _rtf_escape(r.label), "}\\cell")
        for (m, _) in pairs
            print(buf, " \\pard\\intbl\\qc {", m, "}\\cell")
        end
        println(buf, "\\row}")
        if has_aux
            print(buf, "{", _rtf_rowdef(cellxs; bottom = is_last))
            print(buf, "\\pard\\intbl\\ql {}\\cell")
            for (_, a) in pairs
                print(buf, " \\pard\\intbl\\qc {", a, "}\\cell")
            end
            println(buf, "\\row}")
        end
        if tbl.gaps && !is_last
            println(buf, _rtf_empty_row(cellxs))
        end
    end

    for (ri, r) in enumerate(tbl.extra_rows)
        pairs = [_rtf_coef_cell(r.main_nums[ci], r.main_stars[ci], r.aux_cells[ci], tbl.layout) for ci in 1:ncols]
        has_aux = (tbl.layout == :stacked) && any(p -> !isempty(p[2]), pairs)
        is_last = (ri == length(tbl.extra_rows))
        print(buf, "{", _rtf_rowdef(cellxs; top = (ri == 1), bottom = (is_last && !has_aux && !has_fe && !has_st)))
        print(buf, "\\pard\\intbl\\ql {", _rtf_escape(r.label), "}\\cell")
        for (m, _) in pairs
            print(buf, " \\pard\\intbl\\qc {", m, "}\\cell")
        end
        println(buf, "\\row}")
        if has_aux
            print(buf, "{", _rtf_rowdef(cellxs; bottom = (is_last && !has_fe && !has_st)))
            print(buf, "\\pard\\intbl\\ql {}\\cell")
            for (_, a) in pairs
                print(buf, " \\pard\\intbl\\qc {", a, "}\\cell")
            end
            println(buf, "\\row}")
        end
        if tbl.gaps && !is_last
            println(buf, _rtf_empty_row(cellxs))
        end
    end

    for (ri, (lbl, vals)) in enumerate(tbl.fe_rows)
        print(buf, "{", _rtf_rowdef(cellxs; top = (ri == 1), bottom = (ri == length(tbl.fe_rows) && !has_st)))
        print(buf, "\\pard\\intbl\\ql {", _rtf_escape(lbl), "}\\cell")
        for v in vals
            print(buf, " \\pard\\intbl\\qc {", _rtf_escape(v), "}\\cell")
        end
        println(buf, "\\row}")
    end

    for (ri, st) in enumerate(tbl.stat_rows)
        print(buf, "{", _rtf_rowdef(cellxs; top = (ri == 1), bottom = (ri == length(tbl.stat_rows))))
        print(buf, "\\pard\\intbl\\ql {", _stat_label_rtf(st), "}\\cell")
        for v in st.vals
            print(buf, " \\pard\\intbl\\qc {", _rtf_escape(v), "}\\cell")
        end
        println(buf, "\\row}")
    end
end

function _rtf_note_lines(tbl::RegTable)::Vector{String}
    lines = String[]
    !isempty(tbl.auto_note_text) && push!(lines, _rtf_escape(tbl.auto_note_text))
    for n in tbl.notes
        push!(lines, _rtf_escape(n))
    end
    if tbl.show_starlegend && !isempty(tbl.starlevels)
        parts = ["{\\super $sym} {\\i p} < $(_fmt_thr(thr))" for (sym, thr) in tbl.starlevels]
        push!(lines, join(parts, ", "))
    end
    return lines
end

function render_rtf(tbl::RegTable; fragment::Bool = false)::String
    buf = IOBuffer()
    cellxs = _rtf_cellxs(length(tbl.mtitles), tbl.label_mode)
    if fragment
        _rtf_write_panel!(buf, tbl, cellxs)
        return String(take!(buf))
    end
    println(buf, "{\\rtf1\\ansi\\deff0 {\\fonttbl{\\f0\\fnil Times New Roman;}}")
    println(buf, "{\\info {\\author .}{\\company .}{\\title .}{\\creatim\\yr2027\\mo1\\dy1\\hr0\\min0}}")
    println(buf, "\\deflang1033\\plain\\fs24")
    println(buf, "{\\footer\\pard\\qc\\plain\\f0\\fs24\\chpgn\\par}")
    !isempty(tbl.title) && println(buf, "{\\pard\\keepn\\ql ", _rtf_escape(tbl.title), "\\par}")
    println(buf, "{")
    _rtf_write_panel!(buf, tbl, cellxs)
    for n in _rtf_note_lines(tbl)
        println(buf, "{\\pard\\ql\\fs20 $n\\par}")
    end
    println(buf, "}")
    println(buf, "{\\pard \\par}")
    println(buf, "}")
    return String(take!(buf))
end

function render_panels_rtf(panels::AbstractVector{RegTable};
                           title::String = "", notes::Vector{String} = String[],
                           fragment::Bool = false)::String
    ncols = maximum(length(p.mtitles) for p in panels)
    cellxs = _rtf_cellxs(ncols, any(p -> p.label_mode, panels))
    buf = IOBuffer()
    if !fragment
        println(buf, "{\\rtf1\\ansi\\deff0 {\\fonttbl{\\f0\\fnil Times New Roman;}}")
        println(buf, "{\\info {\\author .}{\\company .}{\\title .}{\\creatim\\yr2027\\mo1\\dy1\\hr0\\min0}}")
        println(buf, "\\deflang1033\\plain\\fs24")
        println(buf, "{\\footer\\pard\\qc\\plain\\f0\\fs24\\chpgn\\par}")
        !isempty(title) && println(buf, "{\\pard\\keepn\\ql ", _rtf_escape(title), "\\par}")
        println(buf, "{")
    end
    for p in panels
        _rtf_write_panel!(buf, p, cellxs)
    end
    if !fragment
        for n in notes
            println(buf, "{\\pard\\ql\\fs20 ", _rtf_escape(n), "\\par}")
        end
        println(buf, "}")
        println(buf, "{\\pard \\par}")
        println(buf, "}")
    end
    return String(take!(buf))
end

# ==========================================================================
# 5. HTML (:html) — matches Stata `esttab, html`
# ==========================================================================
function _html_escape(s::AbstractString)::String
    return replace(String(s), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;")
end

function _html_coef_cell(num_str::String, star_str::String, aux_str::String, layout::Symbol)::Tuple{String, String}
    m = _html_escape(num_str) * (isempty(star_str) ? "" : "<sup>$star_str</sup>")
    if layout == :wide
        return isempty(aux_str) ? (m, "") : (m * " " * _html_escape(aux_str), "")
    else
        return m, _html_escape(aux_str)
    end
end

function _html_write_panel!(buf::IOBuffer, tbl::RegTable, span::Int)
    ncols = length(tbl.mtitles)
    if !isempty(tbl.panel_label)
        println(buf, "<tr><td colspan=$span><i>$(_html_escape(tbl.panel_label))</i></td></tr>")
    end
    if !isempty(tbl.mgroups)
        print(buf, "<tr><td></td>")
        ci = 1
        while ci <= ncols
            matched = nothing
            for g in tbl.mgroups
                if first(g[2]) == ci; matched = g; break; end
            end
            if matched !== nothing
                glbl, rng = matched
                print(buf, "<td colspan=$(length(rng)) align=\"center\">$(_html_escape(glbl))</td>")
                ci = last(rng) + 1
            else
                print(buf, "<td></td>")
                ci += 1
            end
        end
        println(buf, "</tr>")
    end
    for (_, vals) in _header_rows(tbl)
        println(buf, "<tr><td>", rpad_disp("", 12), "</td>",
                join(["<td>$(_html_escape(v))</td>" for v in vals]), "</tr>")
    end
    println(buf, "<tr><td colspan=$span><hr></td></tr>")

    for (ri, r) in enumerate(tbl.coef_rows)
        pairs = [r.cells[ci].present ? _html_coef_cell(r.cells[ci].num_str, r.cells[ci].star_str, r.cells[ci].aux_str, tbl.layout) : ("", "")
                 for ci in 1:ncols]
        println(buf, "<tr><td>$(_html_escape(r.label))</td>",
                join(["<td>$m</td>" for (m, _) in pairs]), "</tr>")
        if tbl.layout == :stacked && any(p -> !isempty(p[2]), pairs)
            println(buf, "<tr><td></td>",
                    join(["<td>$a</td>" for (_, a) in pairs]), "</tr>")
        end
        if tbl.gaps && ri < length(tbl.coef_rows)
            println(buf, "<tr><td colspan=$span>&nbsp;</td></tr>")
        end
    end

    if !isempty(tbl.extra_rows)
        println(buf, "<tr><td colspan=$span><hr></td></tr>")
        for (ri, r) in enumerate(tbl.extra_rows)
            pairs = [_html_coef_cell(r.main_nums[ci], r.main_stars[ci], r.aux_cells[ci], tbl.layout) for ci in 1:ncols]
            println(buf, "<tr><td>$(_html_escape(r.label))</td>",
                    join(["<td>$m</td>" for (m, _) in pairs]), "</tr>")
            if tbl.layout == :stacked && any(p -> !isempty(p[2]), pairs)
                println(buf, "<tr><td></td>",
                        join(["<td>$a</td>" for (_, a) in pairs]), "</tr>")
            end
            if tbl.gaps && ri < length(tbl.extra_rows)
                println(buf, "<tr><td colspan=$span>&nbsp;</td></tr>")
            end
        end
    end

    if !isempty(tbl.fe_rows)
        println(buf, "<tr><td colspan=$span><hr></td></tr>")
        for (lbl, vals) in tbl.fe_rows
            println(buf, "<tr><td>$(_html_escape(lbl))</td>",
                    join(["<td>$(_html_escape(v))</td>" for v in vals]), "</tr>")
        end
    end

    if !isempty(tbl.stat_rows)
        println(buf, "<tr><td colspan=$span><hr></td></tr>")
        for st in tbl.stat_rows
            println(buf, "<tr><td>$(_stat_label_html(st))</td>",
                    join(["<td>$(_html_escape(v))</td>" for v in st.vals]), "</tr>")
        end
    end
end

function _html_note_lines(tbl::RegTable)::Vector{String}
    lines = String[]
    !isempty(tbl.auto_note_text) && push!(lines, _html_escape(tbl.auto_note_text))
    for n in tbl.notes
        push!(lines, _html_escape(n))
    end
    if tbl.show_starlegend && !isempty(tbl.starlevels)
        parts = ["<sup>$sym</sup> <i>p</i> < $(_fmt_thr(thr))" for (sym, thr) in tbl.starlevels]
        push!(lines, join(parts, ", "))
    end
    return lines
end

function render_html(tbl::RegTable; fragment::Bool = false, page::Bool = false)::String
    span = length(tbl.mtitles) + 1
    buf = IOBuffer()
    if !fragment
        if page
            println(buf, "<html>\n<head>\n<title>", _html_escape(isempty(tbl.title) ? "estimates table" : tbl.title), "</title>\n</head>\n<body>")
        end
        println(buf, "<table border=\"0\" width=\"*\">")
        !isempty(tbl.title) && println(buf, "<caption>$(_html_escape(tbl.title))</caption>")
        println(buf, "<tr><td colspan=$span><hr></td></tr>")
    end
    _html_write_panel!(buf, tbl, span)
    if !fragment
        println(buf, "<tr><td colspan=$span><hr></td></tr>")
        nlines = _html_note_lines(tbl)
        if !isempty(nlines)
            println(buf, "<tr><td colspan=$span>")
            println(buf, join(nlines, "\n<br />"))
            println(buf, "</td></tr>")
        end
        println(buf, "</table>")
        page && println(buf, "</body>\n</html>")
    end
    return String(take!(buf))
end

function render_panels_html(panels::AbstractVector{RegTable};
                            title::String = "", notes::Vector{String} = String[],
                            fragment::Bool = false, page::Bool = false)::String
    span = maximum(length(p.mtitles) for p in panels) + 1
    buf = IOBuffer()
    if !fragment
        if page
            println(buf, "<html>\n<head>\n<title>", _html_escape(isempty(title) ? "estimates table" : title), "</title>\n</head>\n<body>")
        end
        println(buf, "<table border=\"0\" width=\"*\">")
        !isempty(title) && println(buf, "<caption>$(_html_escape(title))</caption>")
        println(buf, "<tr><td colspan=$span><hr></td></tr>")
    end
    for (pi, p) in enumerate(panels)
        _html_write_panel!(buf, p, span)
        pi < length(panels) && println(buf, "<tr><td colspan=$span><hr></td></tr>")
    end
    if !fragment
        println(buf, "<tr><td colspan=$span><hr></td></tr>")
        if !isempty(notes)
            println(buf, "<tr><td colspan=$span>")
            println(buf, join([_html_escape(n) for n in notes], "\n<br />"))
            println(buf, "</td></tr>")
        end
        println(buf, "</table>")
        page && println(buf, "</body>\n</html>")
    end
    return String(take!(buf))
end

# ==========================================================================
# 6. MARKDOWN (:md)
# ==========================================================================
function render_md(tbl::RegTable; include_title::Bool = true, include_notes::Bool = true)::String
    ncols = length(tbl.mtitles)
    buf = IOBuffer()
    if include_title && !isempty(tbl.title)
        println(buf, "**$(tbl.title)**\n")
    end
    if !isempty(tbl.panel_label)
        println(buf, "*$(tbl.panel_label)*\n")
    end
    hdr = String[""]
    for ci in 1:ncols
        parts = String[]
        tbl.numbers && push!(parts, "($ci)")
        tbl.show_depvars && push!(parts, tbl.depvars[ci])
        (!tbl.show_depvars || tbl.mtitles[ci] != tbl.depvars[ci]) && push!(parts, tbl.mtitles[ci])
        push!(hdr, join(parts, " "))
    end
    println(buf, "| ", join(hdr, " | "), " |")
    println(buf, "| ", join(vcat([":---"], fill(":---:", ncols)), " | "), " |")
    for r in tbl.coef_rows
        mvec = String[r.label]
        avec = String[""]
        any_aux = false
        for ci in 1:ncols
            c = r.cells[ci]
            if !c.present
                push!(mvec, ""); push!(avec, "")
            else
                m, a = _plain_cell_pair(c.num_str, c.star_str, c.aux_str, tbl.layout)
                push!(mvec, m); push!(avec, a)
                !isempty(a) && (any_aux = true)
            end
        end
        println(buf, "| ", join(mvec, " | "), " |")
        if tbl.layout == :stacked && any_aux
            println(buf, "| ", join(avec, " | "), " |")
        end
    end
    for r in tbl.extra_rows
        mvec = String["**$(r.label)**"]
        avec = String[""]
        any_aux = false
        for ci in 1:ncols
            m, a = _plain_cell_pair(r.main_nums[ci], r.main_stars[ci], r.aux_cells[ci], tbl.layout)
            push!(mvec, m); push!(avec, a)
            !isempty(a) && (any_aux = true)
        end
        println(buf, "| ", join(mvec, " | "), " |")
        if tbl.layout == :stacked && any_aux
            println(buf, "| ", join(avec, " | "), " |")
        end
    end
    for (lbl, vals) in tbl.fe_rows
        println(buf, "| ", lbl, " | ", join(vals, " | "), " |")
    end
    for st in tbl.stat_rows
        println(buf, "| ", st.label, " | ", join(st.vals, " | "), " |")
    end
    if include_notes
        nlines = _note_lines_plain(tbl)
        if !isempty(nlines)
            println(buf)
            for n in nlines
                println(buf, "*$n*")
            end
        end
    end
    return String(take!(buf))
end

function render_panels_md(panels::AbstractVector{RegTable};
                          title::String = "", notes::Vector{String} = String[])::String
    buf = IOBuffer()
    !isempty(title) && println(buf, "**$title**\n")
    for p in panels
        println(buf, render_md(p; include_title = false, include_notes = false))
    end
    for n in notes
        println(buf, "*$n*")
    end
    return String(take!(buf))
end

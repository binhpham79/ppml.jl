# High-level DataFrame & @formula APIs (including Stata-style absorb string parser)

# Dummy marker function for StatsModels @formula syntax: fe(col)
struct FixedEffectTerm <: StatsModels.AbstractTerm
    sym::Symbol
end
fe(x) = FixedEffectTerm(x)

function _unwrap_fe_symbol(t)
    if t isa StatsModels.FunctionTerm && t.f === fe
        arg = t.args[1]
        if arg isa StatsModels.Term
            return arg.sym
        elseif arg isa Symbol
            return arg
        end
    end
    return nothing
end

# Extract variable symbols referenced in a term tree (for missing-value dropping)
function _collect_term_syms!(out::Vector{Symbol}, t)
    if t isa StatsModels.Term
        push!(out, t.sym)
    elseif t isa StatsModels.FunctionTerm
        for a in t.args
            _collect_term_syms!(out, a)
        end
    elseif t isa StatsModels.InteractionTerm
        for a in t.terms
            _collect_term_syms!(out, a)
        end
    elseif t isa Tuple || t isa AbstractVector
        for a in t
            _collect_term_syms!(out, a)
        end
    end
    return out
end

# Parse a single Stata-style absorb token like:
#   "et", "i.et", "exp#year", "i.exp#i.year", "country#c.year", "country##c.year",
#   "country##c.(t1 t2)", "v1#v2##c.(s1 s2)", "myfe=exp#year"
function _parse_absorb_token(df::AbstractDataFrame, tok::AbstractString)::AbsorbTerm
    save_target = ""
    s = strip(tok)
    if occursin("=", s)
        parts = split(s, "="; limit = 2)
        save_target = strip(parts[1])
        s = strip(parts[2])
    end

    # Handle c.(v1 v2) group syntax
    slope_group = String[]
    m_grp = match(r"c\.\(([^)]+)\)", s)
    if m_grp !== nothing
        slope_group = String[strip(x) for x in split(m_grp.captures[1]) if !isempty(strip(x))]
        s = replace(s, m_grp.match => "c.__GRP__")
    end

    has_double = occursin("##", s)
    has_intercept = true
    cat_cols = String[]
    slope_cols = String[]

    # Split on ## first if present, else #
    if has_double
        sides = split(s, "##"; limit = 2)
        left_parts = split(sides[1], "#")
        right_parts = split(sides[2], "#")
        for p in left_parts
            pt = strip(p)
            isempty(pt) && continue
            if startswith(pt, "i.")
                push!(cat_cols, pt[3:end])
            elseif startswith(pt, "c.")
                error("continuous variable $pt cannot be on the left side of ## in absorb()")
            else
                push!(cat_cols, pt)
            end
        end
        for p in right_parts
            pt = strip(p)
            isempty(pt) && continue
            if pt == "c.__GRP__"
                append!(slope_cols, slope_group)
            elseif startswith(pt, "c.")
                push!(slope_cols, pt[3:end])
            elseif startswith(pt, "i.")
                push!(cat_cols, pt[3:end])
            else
                push!(cat_cols, pt)
            end
        end
        has_intercept = true
    else
        parts = split(s, "#")
        for p in parts
            pt = strip(p)
            isempty(pt) && continue
            if pt == "c.__GRP__"
                append!(slope_cols, slope_group)
            elseif startswith(pt, "c.")
                push!(slope_cols, pt[3:end])
            elseif startswith(pt, "i.")
                push!(cat_cols, pt[3:end])
            else
                push!(cat_cols, pt)
            end
        end
        # In Stata: i.id#c.z has NO intercept; i.id##c.z HAS intercept
        has_intercept = isempty(slope_cols)
    end

    isempty(cat_cols) && error("absorb token '$tok' must contain at least one categorical variable")
    ids = [collect(df[!, Symbol(c)]) for c in cat_cols]
    name = join(cat_cols, "#")
    if isempty(slope_cols)
        return AbsorbTerm(ids; name = name, has_intercept = has_intercept,
                          save_target = save_target)
    else
        S = Matrix{Float64}(undef, nrow(df), length(slope_cols))
        for (j, sc) in enumerate(slope_cols)
            S[:, j] = Float64.(df[!, Symbol(sc)])
        end
        return AbsorbTerm(ids; name = name, has_intercept = has_intercept,
                          slopes = S, slope_names = slope_cols,
                          save_target = save_target)
    end
end

# Expand compact Stata string like "exp#year imp#year country##c.(t1 t2)" respecting parentheses
function _split_absorb_string(s::AbstractString)::Vector{String}
    tokens = String[]
    buf = IOBuffer()
    depth = 0
    for ch in s
        if ch == '('
            depth += 1
            write(buf, ch)
        elseif ch == ')'
            depth = max(0, depth - 1)
            write(buf, ch)
        elseif isspace(ch) && depth == 0
            t = strip(String(take!(buf)))
            !isempty(t) && push!(tokens, t)
        else
            write(buf, ch)
        end
    end
    t = strip(String(take!(buf)))
    !isempty(t) && push!(tokens, t)
    return tokens
end

function _resolve_absorb(df::AbstractDataFrame, absorb)::Tuple{Vector{AbsorbTerm}, Vector{Symbol}}
    if absorb === nothing || (absorb isa AbstractVector && isempty(absorb)) ||
       (absorb isa AbstractString && isempty(strip(absorb)))
        return AbsorbTerm[], Symbol[]
    elseif absorb isa AbstractString
        toks = _split_absorb_string(absorb)
        terms = [_parse_absorb_token(df, t) for t in toks]
        cols = Symbol[]
        for t in toks
            s = occursin("=", t) ? split(t, "="; limit=2)[2] : t
            s = replace(s, r"[()#]|c\.|i\." => " ")
            for part in split(s)
                !isempty(part) && push!(cols, Symbol(part))
            end
        end
        return terms, unique(cols)
    elseif absorb isa Symbol
        return [AbsorbTerm(df[!, absorb]; name = String(absorb))], [absorb]
    elseif absorb isa AbsorbTerm
        return [absorb], Symbol[]
    elseif absorb isa AbstractVector
        terms = AbsorbTerm[]
        cols = Symbol[]
        for item in absorb
            if item isa Symbol
                push!(terms, AbsorbTerm(df[!, item]; name = String(item)))
                push!(cols, item)
            elseif item isa Tuple
                syms = Symbol[s for s in item]
                ids = [collect(df[!, s]) for s in syms]
                nm = join(String.(syms), "#")
                push!(terms, AbsorbTerm(ids; name = nm))
                append!(cols, syms)
            elseif item isa AbstractString
                push!(terms, _parse_absorb_token(df, item))
            elseif item isa AbsorbTerm
                push!(terms, item)
            else
                error("unsupported absorb specification element: $item")
            end
        end
        return terms, unique(cols)
    else
        error("unsupported absorb specification: $absorb")
    end
end

function _resolve_cluster(df::AbstractDataFrame, cluster)::Tuple{Vector{Vector}, Vector{String}, Vector{Symbol}}
    cluster === nothing && return Vector[], String[], Symbol[]
    if cluster isa Symbol
        return Vector[collect(df[!, cluster])], [String(cluster)], [cluster]
    elseif cluster isa AbstractString
        toks = split(strip(cluster))
        cl_vecs = Vector[]
        cl_names = String[]
        cl_cols = Symbol[]
        for tok in toks
            parts = [Symbol(p) for p in split(tok, "#") if !isempty(p)]
            append!(cl_cols, parts)
            if length(parts) == 1
                push!(cl_vecs, collect(df[!, parts[1]]))
                push!(cl_names, String(parts[1]))
            else
                ids = [collect(df[!, p]) for p in parts]
                codes, _ = encode_interaction(ids)
                push!(cl_vecs, codes)
                push!(cl_names, join(String.(parts), "#"))
            end
        end
        return cl_vecs, cl_names, unique(cl_cols)
    elseif cluster isa Tuple || cluster isa AbstractVector
        cl_vecs = Vector[]
        cl_names = String[]
        cl_cols = Symbol[]
        for item in cluster
            if item isa Symbol
                push!(cl_vecs, collect(df[!, item]))
                push!(cl_names, String(item))
                push!(cl_cols, item)
            elseif item isa Tuple
                syms = Symbol[s for s in item]
                append!(cl_cols, syms)
                codes, _ = encode_interaction([collect(df[!, s]) for s in syms])
                push!(cl_vecs, codes)
                push!(cl_names, join(String.(syms), "#"))
            elseif item isa AbstractString
                v, n, c = _resolve_cluster(df, item)
                append!(cl_vecs, v); append!(cl_names, n); append!(cl_cols, c)
            else
                error("unsupported cluster specification: $item")
            end
        end
        return cl_vecs, cl_names, unique(cl_cols)
    else
        error("unsupported cluster specification: $cluster")
    end
end

"""
    ppmlhdfe(df::AbstractDataFrame, depvar::Symbol, xvars::Vector{Symbol}; absorb=nothing, cluster=nothing, ...)

DataFrame column-name API for `ppmlhdfe`.
`absorb` accepts:
- `nothing` / `[]` (`noabsorb`)
- `[:et, :it, :pair]` (single or interacted tuple `(:exp, :year)`)
- Stata-style string, e.g. `"exp#year imp#year exp#imp"` or `"country##c.year"` or `"id##c.(t1 t2)"`
`cluster` accepts a `Symbol`, a `Tuple`/`Vector` of `Symbol`s (multi-way clustering), or a Stata string like `"exp#imp year"`.
"""
function _collect_spec_cols(depvar::Symbol, xvars::Vector{Symbol}, absorb, cluster;
                            extra::Vector{Symbol} = Symbol[])::Vector{Symbol}
    cols = Symbol[depvar]
    append!(cols, xvars)
    if absorb isa AbstractString
        for tok in _split_absorb_string(absorb)
            s = occursin("=", tok) ? split(tok, "="; limit=2)[2] : tok
            s = replace(s, r"[()#]|c\.|i\." => " ")
            for part in split(s)
                !isempty(part) && push!(cols, Symbol(part))
            end
        end
    elseif absorb isa Symbol
        push!(cols, absorb)
    elseif absorb isa AbstractVector
        for item in absorb
            if item isa Symbol
                push!(cols, item)
            elseif item isa Tuple
                append!(cols, Symbol[s for s in item])
            elseif item isa AbstractString
                s = occursin("=", item) ? split(item, "="; limit=2)[2] : item
                s = replace(s, r"[()#]|c\.|i\." => " ")
                for part in split(s)
                    !isempty(part) && push!(cols, Symbol(part))
                end
            end
        end
    end
    if cluster isa Symbol
        push!(cols, cluster)
    elseif cluster isa AbstractString
        for tok in split(strip(cluster))
            for p in split(tok, "#")
                !isempty(p) && push!(cols, Symbol(p))
            end
        end
    elseif cluster isa Tuple || cluster isa AbstractVector
        for item in cluster
            if item isa Symbol
                push!(cols, item)
            elseif item isa Tuple
                append!(cols, Symbol[s for s in item])
            elseif item isa AbstractString
                for tok in split(strip(item))
                    for p in split(tok, "#")
                        !isempty(p) && push!(cols, Symbol(p))
                    end
                end
            end
        end
    end
    append!(cols, extra)
    return unique(cols)
end

function _parse_formula_inputs(df::AbstractDataFrame, f::StatsModels.FormulaTerm;
                               absorb = nothing, cluster = nothing,
                               extra_cols::Vector{Symbol} = Symbol[])
    rhs_raw = f.rhs isa StatsModels.MatrixTerm ? f.rhs.terms :
              f.rhs isa Tuple ? collect(f.rhs) : [f.rhs]

    reg_terms = Any[]
    fe_specs = Any[]
    all_syms = Symbol[]
    _collect_term_syms!(all_syms, f.lhs)

    for term in rhs_raw
        _collect_term_syms!(all_syms, term)
        if term isa StatsModels.ConstantTerm
            continue
        elseif (s = _unwrap_fe_symbol(term)) !== nothing
            push!(fe_specs, (:cat, [s], Symbol[]))
        elseif term isa StatsModels.InteractionTerm
            cats = Symbol[]
            conts = Symbol[]
            for part in term.terms
                fs = _unwrap_fe_symbol(part)
                if fs !== nothing
                    push!(cats, fs)
                elseif part isa StatsModels.Term
                    push!(conts, part.sym)
                else
                    error("unsupported term inside fe() interaction: $part")
                end
            end
            if isempty(cats)
                push!(reg_terms, term)
            else
                push!(fe_specs, (:inter, cats, conts))
            end
        else
            push!(reg_terms, term)
        end
    end

    all_syms = _collect_spec_cols(:__unused__, all_syms, absorb, cluster; extra = extra_cols)
    filter!(!=(:__unused__), all_syms)
    sub_df = dropmissing(df, all_syms)

    lhs_sym = f.lhs isa StatsModels.Term ? f.lhs.sym : :y
    sch_lhs = StatsModels.schema(f.lhs, sub_df)
    lhs_applied = StatsModels.apply_schema(f.lhs, sch_lhs)
    y = Float64.(StatsModels.modelcols(lhs_applied, sub_df))

    if isempty(reg_terms)
        X = zeros(Float64, nrow(sub_df), 0)
        xnames = String[]
    else
        rhs_formula = f.lhs ~ sum(reg_terms)
        sch_rhs = StatsModels.schema(rhs_formula, sub_df)
        rhs_applied = StatsModels.apply_schema(rhs_formula, sch_rhs)
        terms_app = rhs_applied.rhs isa StatsModels.MatrixTerm ? rhs_applied.rhs.terms :
                    rhs_applied.rhs isa Tuple ? collect(rhs_applied.rhs) : [rhs_applied.rhs]
        no_const_terms = [t for t in terms_app if !(t isa StatsModels.ConstantTerm)]
        if isempty(no_const_terms)
            X = zeros(Float64, nrow(sub_df), 0)
            xnames = String[]
        else
            X_parts = Matrix{Float64}[]
            xnames = String[]
            for t in no_const_terms
                mc = StatsModels.modelcols(t, sub_df)
                if mc isa AbstractVector
                    push!(X_parts, reshape(Float64.(mc), :, 1))
                else
                    push!(X_parts, Matrix{Float64}(mc))
                end
                cn = StatsModels.coefnames(t)
                if cn isa AbstractString
                    push!(xnames, String(cn))
                else
                    append!(xnames, String.(cn))
                end
            end
            X = hcat(X_parts...)
        end
    end

    abs_terms = AbsorbTerm[]
    for (kind, cats, conts) in fe_specs
        ids = [collect(sub_df[!, c]) for c in cats]
        nm = join(String.(cats), "#")
        if kind == :cat || isempty(conts)
            push!(abs_terms, AbsorbTerm(ids; name = nm, has_intercept = true))
        else
            S = Matrix{Float64}(undef, nrow(sub_df), length(conts))
            for (j, sc) in enumerate(conts)
                S[:, j] = Float64.(sub_df[!, sc])
            end
            push!(abs_terms, AbsorbTerm(ids; name = nm, has_intercept = false,
                                        slopes = S, slope_names = String.(conts)))
        end
    end
    if absorb !== nothing
        extra_terms, _ = _resolve_absorb(sub_df, absorb)
        append!(abs_terms, extra_terms)
    end
    cl_vecs, cl_names, _ = _resolve_cluster(sub_df, cluster)
    return sub_df, lhs_sym, y, X, xnames, abs_terms, cl_vecs, cl_names
end

function ppmlhdfe(df::AbstractDataFrame,
                  depvar::Symbol,
                  xvars::Vector{Symbol} = Symbol[];
                  absorb = nothing,
                  cluster = nothing,
                  offset::Union{Nothing, Symbol} = nothing,
                  exposure::Union{Nothing, Symbol} = nothing,
                  weights::Union{Nothing, Symbol} = nothing,
                  weight_type::Symbol = :none,
                  guess::Symbol = :simple,
                  guess_var::Union{Nothing, Symbol} = nothing,
                  kwargs...)::PPMLResult
    extra = Symbol[]
    offset !== nothing && push!(extra, offset)
    exposure !== nothing && push!(extra, exposure)
    weights !== nothing && push!(extra, weights)
    guess_var !== nothing && push!(extra, guess_var)
    cols = _collect_spec_cols(depvar, xvars, absorb, cluster; extra = extra)
    sub_df = dropmissing(df, cols)

    abs_terms, _ = _resolve_absorb(sub_df, absorb)
    cl_vecs, cl_names, _ = _resolve_cluster(sub_df, cluster)

    y = Float64.(sub_df[!, depvar])
    X = isempty(xvars) ? zeros(Float64, nrow(sub_df), 0) :
        Matrix{Float64}(sub_df[:, xvars])
    off_vec = offset === nothing ? nothing : Float64.(sub_df[!, offset])
    exp_vec = exposure === nothing ? nothing : Float64.(sub_df[!, exposure])
    w_vec = weights === nothing ? nothing : Float64.(sub_df[!, weights])
    w_type = (weights !== nothing && weight_type == :none) ? :pweight : weight_type
    g_vec = guess_var === nothing ? nothing : Float64.(sub_df[!, guess_var])

    ppmlhdfe(
        y, X, abs_terms;
        depvar = String(depvar),
        xvars = String.(xvars),
        offset = off_vec,
        exposure = exp_vec,
        weights = w_vec,
        weight_type = w_type,
        weight_var = weights === nothing ? "" : String(weights),
        cluster = isempty(cl_vecs) ? nothing : cl_vecs,
        cluster_names = cl_names,
        guess = guess,
        guess_var = g_vec,
        kwargs...
    )
end

"""
    ppmlhdfe(df::AbstractDataFrame, f::StatsModels.FormulaTerm; absorb=nothing, cluster=nothing, ...)

`@formula` API for `ppmlhdfe`, e.g.:
```julia
ppmlhdfe(df, @formula(y ~ x1 + x2 + fe(et) + fe(it) + fe(pair)); cluster = :pair)
ppmlhdfe(df, @formula(y ~ x1 + x2 + fe(exp)&fe(year) + fe(country)&time); cluster = (:exp, :imp))
```
Also allows passing `absorb = ...` explicitly alongside a formula without `fe(...)` terms.
"""
function ppmlhdfe(df::AbstractDataFrame,
                  f::StatsModels.FormulaTerm;
                  absorb = nothing,
                  cluster = nothing,
                  offset::Union{Nothing, Symbol} = nothing,
                  exposure::Union{Nothing, Symbol} = nothing,
                  weights::Union{Nothing, Symbol} = nothing,
                  weight_type::Symbol = :none,
                  guess::Symbol = :simple,
                  guess_var::Union{Nothing, Symbol} = nothing,
                  kwargs...)::PPMLResult
    extra = Symbol[]
    offset !== nothing && push!(extra, offset)
    exposure !== nothing && push!(extra, exposure)
    weights !== nothing && push!(extra, weights)
    guess_var !== nothing && push!(extra, guess_var)
    sub_df, lhs_sym, y, X, xnames, abs_terms, cl_vecs, cl_names =
        _parse_formula_inputs(df, f; absorb = absorb, cluster = cluster, extra_cols = extra)

    off_vec = offset === nothing ? nothing : Float64.(sub_df[!, offset])
    exp_vec = exposure === nothing ? nothing : Float64.(sub_df[!, exposure])
    w_vec = weights === nothing ? nothing : Float64.(sub_df[!, weights])
    w_type = (weights !== nothing && weight_type == :none) ? :pweight : weight_type
    g_vec = guess_var === nothing ? nothing : Float64.(sub_df[!, guess_var])

    ppmlhdfe(
        y, X, abs_terms;
        depvar = String(lhs_sym),
        xvars = xnames,
        offset = off_vec,
        exposure = exp_vec,
        weights = w_vec,
        weight_type = w_type,
        weight_var = weights === nothing ? "" : String(weights),
        cluster = isempty(cl_vecs) ? nothing : cl_vecs,
        cluster_names = cl_names,
        guess = guess,
        guess_var = g_vec,
        kwargs...
    )
end

"""
    reghdfe(df::AbstractDataFrame, depvar::Symbol, xvars::Vector{Symbol}; absorb=nothing, cluster=nothing, vce=nothing, ...)

DataFrame column-name API for native linear `reghdfe`.
Supports the same `absorb` and `cluster` syntax as `ppmlhdfe`:
- `absorb`: `nothing` / `[]`, `[:fe1, :fe2]`, tuples `(:exp, :year)`, or Stata string `"exp#year country##c.year"`
- `cluster`: `Symbol`, `Tuple`/`Vector` of `Symbol`s, or Stata string `"exp#imp year"`
- `vce`: `:unadjusted`, `:robust`, or `:cluster` (auto-upgrades `:unadjusted` to `:robust` for `:pweight`)
"""
function reghdfe(df::AbstractDataFrame,
                 depvar::Symbol,
                 xvars::Vector{Symbol} = Symbol[];
                 absorb = nothing,
                 cluster = nothing,
                 weights::Union{Nothing, Symbol} = nothing,
                 weight_type::Symbol = :none,
                 kwargs...)::RegHDFEResult
    extra = weights === nothing ? Symbol[] : Symbol[weights]
    cols = _collect_spec_cols(depvar, xvars, absorb, cluster; extra = extra)
    sub_df = dropmissing(df, cols)

    abs_terms, _ = _resolve_absorb(sub_df, absorb)
    cl_vecs, cl_names, _ = _resolve_cluster(sub_df, cluster)

    y = Float64.(sub_df[!, depvar])
    X = isempty(xvars) ? zeros(Float64, nrow(sub_df), 0) :
        Matrix{Float64}(sub_df[:, xvars])
    w_vec = weights === nothing ? nothing : Float64.(sub_df[!, weights])
    w_type = (weights !== nothing && weight_type == :none) ? :pweight : weight_type

    reghdfe(
        y, X, abs_terms;
        depvar = String(depvar),
        xvars = String.(xvars),
        weights = w_vec,
        weight_type = w_type,
        weight_var = weights === nothing ? "" : String(weights),
        cluster = isempty(cl_vecs) ? nothing : cl_vecs,
        cluster_names = cl_names,
        kwargs...
    )
end

"""
    reghdfe(df::AbstractDataFrame, f::StatsModels.FormulaTerm; absorb=nothing, cluster=nothing, vce=nothing, ...)

`@formula` API for native linear `reghdfe`, e.g.:
```julia
reghdfe(df, @formula(y ~ x1 + x2 + fe(id) + fe(year)); cluster = :id)
reghdfe(df, @formula(y ~ x1 + x2 + fe(exp)&fe(year) + fe(country)&time); cluster = (:exp, :imp))
```
Also allows passing `absorb = ...` explicitly alongside a formula without `fe(...)` terms.
"""
function reghdfe(df::AbstractDataFrame,
                 f::StatsModels.FormulaTerm;
                 absorb = nothing,
                 cluster = nothing,
                 weights::Union{Nothing, Symbol} = nothing,
                 weight_type::Symbol = :none,
                 kwargs...)::RegHDFEResult
    extra = weights === nothing ? Symbol[] : Symbol[weights]
    sub_df, lhs_sym, y, X, xnames, abs_terms, cl_vecs, cl_names =
        _parse_formula_inputs(df, f; absorb = absorb, cluster = cluster, extra_cols = extra)

    w_vec = weights === nothing ? nothing : Float64.(sub_df[!, weights])
    w_type = (weights !== nothing && weight_type == :none) ? :pweight : weight_type

    reghdfe(
        y, X, abs_terms;
        depvar = String(lhs_sym),
        xvars = xnames,
        weights = w_vec,
        weight_type = w_type,
        weight_var = weights === nothing ? "" : String(weights),
        cluster = isempty(cl_vecs) ? nothing : cl_vecs,
        cluster_names = cl_names,
        kwargs...
    )
end

"""
    ppml_fe_bias(df::AbstractDataFrame, depvar::Symbol, xvars::Vector{Symbol}; i, j, t=nothing, lambda, beta=nothing, ...)

DataFrame overload matching Stata's `ppml_fe_bias y x1 x2, i(exp) j(imp) t(year) lambda(mu) beta(b)`.
Note: Like Stata's `ppml_fe_bias.ado`, this command is **unweighted** (targets unweighted 2-way/3-way gravity PPML).
"""
function ppml_fe_bias(df::AbstractDataFrame,
                      depvar::Symbol,
                      xvars::Vector{Symbol};
                      i::Symbol,
                      j::Symbol,
                      t::Union{Nothing, Symbol} = nothing,
                      lambda::Symbol,
                      beta::Union{Nothing, AbstractVector{<:Real}} = nothing,
                      twoway::Bool = false,
                      kwargs...)::BiasResult
    if !twoway && t === nothing
        error("t must be provided unless twoway = true")
    end
    cols = unique(vcat(depvar, xvars, [i, j, lambda], t === nothing ? Symbol[] : [t]))
    sub_df = dropmissing(df, cols)
    y = Float64.(sub_df[!, depvar])
    X = Matrix{Float64}(sub_df[:, xvars])
    ti = t === nothing ? ones(Int, nrow(sub_df)) : collect(sub_df[!, t])
    lam = Float64.(sub_df[!, lambda])
    ppml_fe_bias(
        y, X, collect(sub_df[!, i]), collect(sub_df[!, j]), ti, lam;
        beta = beta,
        depvar = String(depvar),
        xvars = String.(xvars),
        i_name = String(i),
        j_name = String(j),
        t_name = t === nothing ? "t" : String(t),
        twoway = twoway,
        kwargs...
    )
end

"""
    ppml_fe_bias(df::AbstractDataFrame, res::PPMLResult; i, j, t=nothing, ...)

Convenience overload that extracts `y`, `X`, `lambda = res.mu`, and `beta = res.coef[1:k]`
directly on `res.sample` from a fitted `ppmlhdfe` result.

Note: Like Stata's `ppml_fe_bias.ado`, `ppml_fe_bias` is **unweighted**. Calling it on a
weighted `PPMLResult` (`weight_type != :none`) emits a warning and applies the unweighted
Weidner–Zylkin (2021) formulas.
"""
function ppml_fe_bias(df::AbstractDataFrame,
                      res::PPMLResult;
                      i::Symbol,
                      j::Symbol,
                      t::Union{Nothing, Symbol} = nothing,
                      twoway::Bool = false,
                      kwargs...)::BiasResult
    if !twoway && t === nothing
        error("t must be provided unless twoway = true")
    end
    if res.weight_type != :none
        @warn "ppml_fe_bias is unweighted (matching Stata's ppml_fe_bias.ado) and does not incorporate $(res.weight_type) weights from the PPMLResult."
    end
    k = length(res.coef) - 1
    kept_idx = [j for j in 1:k if !res.omitted[j]]
    sub_i = collect(df[res.sample, i])
    sub_j = collect(df[res.sample, j])
    sub_t = t === nothing ? ones(Int, length(res.sample)) : collect(df[res.sample, t])
    ppml_fe_bias(
        res.y, res.X[:, kept_idx], sub_i, sub_j, sub_t, res.mu;
        beta = res.coef[kept_idx],
        depvar = res.depvar,
        xvars = res.varnames[kept_idx],
        i_name = String(i),
        j_name = String(j),
        t_name = t === nothing ? "t" : String(t),
        twoway = twoway,
        kwargs...
    )
end

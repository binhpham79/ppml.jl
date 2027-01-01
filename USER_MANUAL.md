# PPML.jl User Manual

**High-Dimensional Fixed Effects Poisson Pseudo-Maximum Likelihood (`ppmlhdfe`), Linear HDFE Regression (`reghdfe`), Extended Three-Way Fixed Effects PPML (`etwfe_ppml`), Analytical Bias Correction (`ppml_fe_bias`), Post-Estimation (`predict`, `lincom`, `wald_test`), and Stata-Compatible Table Export (`esttab`) in Julia.**

This manual is designed for both **applied researchers** and **AI coding assistants (Claude, GPT, Gemini, etc.)** so the module can be used reliably as a fast, one-stop drop-in replacement for Stata's `ppmlhdfe`, `reghdfe`, `ppml_fe_bias`, and `esttab` workflows.

---

## Table of Contents

1. [Overview & Verified Performance vs. Stata](#1-overview--verified-performance-vs-stata)
2. [Directory Structure & Dependencies](#2-directory-structure--dependencies)
3. [Quick Start & Setup](#3-quick-start--setup)
4. [Stata → Julia Cheat Sheet](#4-stata--julia-cheat-sheet)
5. [Core API Reference](#5-core-api-reference)
   - [`ppmlhdfe` (DataFrame, `@formula`, and Matrix APIs)](#51-ppmlhdfe)
   - [`reghdfe` (Native Linear HDFE — DataFrame, `@formula`, and Matrix APIs)](#51b-reghdfe)
   - [`etwfe_ppml` & `aggregate` (Wooldridge 2023 / Nagengast & Yotov 2025)](#51c-etwfe_ppml--aggregate)
   - [`predict` (PPML & Linear HDFE Post-Estimation)](#52-predict)
   - [`lincom` & `wald_test`](#53-lincom--wald_test)
   - [`ppml_fe_bias` (Weidner & Zylkin, 2021)](#54-ppml_fe_bias)
   - [`print_results` & `print_bias_results`](#55-print_results--print_bias_results)
   - [`EstStore`, `eststo!`, `estclear!`, `esttab`, `esttab_panels`](#56-esttab--multi-model-tables)
   - [Return Structs (`PPMLResult`, `RegHDFEResult`, `BiasResult`, `LincomResult`, `WaldResult`, `RegTable`)](#57-return-structs)
6. [Use Cases & Copy-Paste Recipes](#6-use-cases--copy-paste-recipes)
7. [Replacing a Stata `.do` File (End-to-End Template)](#7-replacing-a-stata-do-file-end-to-end-template)
8. [Guide for AI Assistants & Porting Notes](#8-guide-for-ai-assistants--porting-notes)
9. [Exact Parity Notes & Known Differences from Stata](#9-exact-parity-notes--known-differences-from-stata)
10. [Verification & Running the Test Suites](#10-verification--running-the-test-suites)

---

## 1. Overview & Verified Performance vs. Stata

This module mirrors the exact algorithms and source code of:
- **`ppmlhdfe` v2.3.3** (Correia, Guimarães, & Zylkin, 2020) and its HDFE backend **`reghdfe5.mata`**, including:
  - Multi-way categorical & interacted fixed effects (`exp#year`, etc.)
  - Absorbed individual continuous slopes (`i.fe#c.z`, `i.fe##c.z`, `i.fe##c.(z1 z2)`)
  - All 4 separation-detection methods (`:fe`, `:simplex`, `:relu`/`:ir`, `:mu`) + `tagsep` certificate of separation
  - Collinearity detection matching Stata's `invsym` sweep (`reghdfe_rmcoll`)
  - Exact Neumaier compensated summation (`quadsum`, `quadcross`) and variable standardization
  - Multi-way clustering ($Q$-way inclusion-exclusion) with Cameron–Gelbach–Miller (2011) PSD repair
  - Weights (`:fweight`, `:pweight`, `:aweight`), `offset` / `exposure`, `noabsorb`, FE-only ($k = 0$), `d`, and `savefe`
  - All 11 `predict` modes and `eform` / `irr`
- **`reghdfe` v6.13 / `reghdfe5.mata`** (Correia, 2016) — native linear HDFE regression:
  - Exact linear finite-sample VCE adjustments (`:unadjusted`, `:robust`, 1-way & multi-way `:cluster` with `nested_adj = (df_a_nested > 0 ? 1 : 0)` and `reghdfe` v6's `report_constant`-aware CGM PSD fix)
  - Weights (`:none`, `:aweight`, `:pweight` auto-upgrading to `:robust`, `:fweight`), absorbed slopes (`i.fe#c.z`, `i.fe##c.z`, slope-only without `_cons`), `noabsorb`, `d`, `savefe`
  - Exact Student-$t(\text{df}_r)$ inference, joint Wald $F(\text{df}_m, \text{df}_r)$ test, $R^2$, Adj. $R^2$, Within $R^2$, Adj. Within $R^2$, Root MSE, `ll`, `ll_0`
- **`etwfe_ppml` / `jwdid` v2.21 (`method(ppmlhdfe)`)** (Wooldridge, 2023; Nagengast & Yotov, 2025, *AEJ: Applied Economics* 17(1): 271–296):
  - Heterogeneity-robust staggered DiD inside 3-way structural gravity (`exp#year`, `imp#year`, `exp#imp`, domestic flows preserved) or generic panels (`ivar`, `tvar`)
  - Supports `:notyet` (default) and `:never` (pre-treatment leads + joint pre-trend Wald test), anticipation, auto-detected period `gap` (handles 4-/5-year gravity intervals), reversal guards (`:error`, `:absorbing`, `:first_spell`), always-treated & no-never-treated fallbacks, upfront all-zero cell separation dropping, `controls`, and Wooldridge `het_controls`
  - `aggregate(res, :simple | :event | :group | :calendar | :cell)` with analytical delta-method SEs across `:log`, `:pct_of_avg`, `:avg_pct`, and `:level` (ASF) scales and `:obs`, `:equal`, `:cohort_equal`, `:baseline_trade`, and custom weights
- **`ppml_fe_bias` v1.1** (Weidner & Zylkin, 2021, arXiv:1909.01327):
  - Targets standard **unweighted** 2-way/3-way gravity PPML (matching Stata's `ppml_fe_bias.ado`; emits a warning if called on a weighted `PPMLResult`)
  - Three-way gravity analytical bias & cluster-robust SE corrections (`exact` and `approx` 13-term algebraic form)
  - Two-way gravity SE correction (`twoway = true`)
  - Pan & Schreiber (1991) Newton–Schultz generalized inverse (`:newton`, matching Stata's `rm_newtinv(A, 30, 1e-12)`) or exact SVD Moore–Penrose (`:pinv`)
- **`esttab` v2.0.6** (Ben Jann):
  - Output formats compatible with Stata downstream scripts across `:fixed` (`.txt`), `:tab` (`.tsv`), `:csv` (Excel-safe `="..."`), `:csv` with `plain = true` (`"b/se"`), `:scsv`, `:tex`, `:booktabs`, `fragment = true`, `:rtf` (Word), `:html`, `:md`, plus bonus `csv_mode = :numeric` and `esttab_panels`.

### Verified Benchmark (Real JIE Gravity Panel, 18 Models)
Measured on the same Windows workstation (`Julia 1.13.6`, `-t auto`, 20 threads vs. `Stata/BE 19.0`), replicating all 18 `ppmlhdfe` commands (plus 2 `lincom` tests) with $N = 115{,}092\text{–}116{,}640$, ~9,400 fixed effects (`exp_yr_id`, `imp_yr_id`, `dyad_id`), 3,240 clusters (`pair_undir_id`), 5–24 regressors, `tol = 1e-8`:

| Metric | Julia `PPML` (`-t auto`) | Stata/BE 19.0 `ppmlhdfe` | Comparison |
| :--- | :---: | :---: | :---: |
| Total estimation time (18 models) | **65.39 s** | **603.60 s** (10m 04s) | **9.23× faster** (7.4×–12.3× per model) |
| Estimation + JIT warm-up + `.dta` load | **101.03 s** | 606.63 s | **6.00× faster** |
| Max `\|Δb\|` (all vars + `_cons` ≈ 7.1) | — | — | **4.69 × 10⁻⁷** *(Stata print rounding)* |
| Max `\|Δse\|` | — | — | **4.96 × 10⁻⁸** *(Stata print rounding)* |
| Max `deviance` relative error | — | — | **1.14 × 10⁻⁹** |
| Max `ll` relative error | — | — | **8.20 × 10⁻¹⁰** |
| `N` and `N_clust` agreement | 18 / 18 | 18 / 18 | **Exact** |
| `lincom` `va_3rd_all` (`d_2224 + dchn_2224`) | `0.0621706 (0.0114232)` | `0.0621706 (0.0114232)` | `\|Δb\| = 2.0e-8, \|Δse\| = 2.2e-8` |
| `lincom` `va_3rd_str` (`d_2224 + dchn_2224`) | `0.0762629 (0.0227733)` | `0.0762629 (0.0227733)` | `\|Δb\| = 9.6e-10, \|Δse\| = 3.7e-8` |

> **Note:** Stata/BE is single-threaded, whereas Julia uses multi-threading across regressor columns in `partial_out!` (`Threads.@threads`).

---

## 2. Directory Structure & Dependencies

```text
Z:\RESEARCH\Julia\PPML\
├── Project.toml                 # Julia environment (CSV, DataFrames, ReadStatTables, StatsModels + stdlibs)
├── Manifest.toml                # Pinned dependency graph
├── src/
│   ├── PPML.jl                  # Main module & exports + legacy ppml() wrapper
│   ├── types.jl                 # Factor, BipartiteGraph, HDFEObject, AbsorbTerm, DoFRow, PPMLResult, RegHDFEResult, BiasResult
│   ├── utils.jl                 # Compensated sums, invsym_sweep, reghdfe_rmcoll, pivoted QR, betainc/t/F helpers, libm ccalls
│   ├── hdfe.jl                  # Singleton/FE-sep cascade, slopes, transforms, CG/SD/Aitken/Hybrid, DoF, store_alphas
│   ├── separation_simplex.jl    # Modified Simplex separation detection (ppmlhdfe_separation_simplex.mata)
│   ├── separation_relu.jl       # Iterated Rectifier / ReLU separation + LSE weighting + tagsep certificate
│   ├── vce.jl                   # Robust, multi-way cluster (2^Q - 1), CGM PSD repair (incl. reghdfe v6 report_constant), partitioned _cons VCV
│   ├── irls.jl                  # Core ppmlhdfe() and inner_irls!() (incl. BLAS fastsolve_ls for K >= 32)
│   ├── reghdfe.jl               # Core linear reghdfe() with finite-sample VCE adjustments
│   ├── etwfe.jl                 # etwfe_ppml(), aggregate(), to_dataframe() (Wooldridge 2023 / Nagengast-Yotov 2025)
│   ├── postestimation.jl        # predict() for PPMLResult (11 modes) and RegHDFEResult (5 modes)
│   ├── fe_bias.jl               # ppml_fe_bias() (unweighted; 3-way exact/approx + 2-way + Newton-Schultz/pinv)
│   ├── formatting.jl            # Shared formatting utilities (stars, quantiles, fixed decimals, Unicode padding)
│   ├── report.jl                # Single-model Stata-style console output: print_results(), print_bias_results()
│   ├── lincom.jl                # lincom(), wald_test(), LincomResult, WaldResult (z/chi2 for PPML, t/F for reghdfe)
│   ├── esttab.jl                # EstStore, eststo!, estclear!, RegTable, esttab(), esttab_panels()
│   ├── esttab_backends.jl       # 9 Stata-compatible output backends (:fixed, :tab, :csv, :scsv, :tex, :booktabs, :rtf, :html, :md)
│   └── dataframe_api.jl         # DataFrame API, Stata absorb() string parser, @formula API (fe())
├── test/
│   ├── runtests.jl              # 39 core PPML unit & API tests (no Stata required)
│   ├── test_reghdfe.jl          # 47 native reghdfe & API polish tests (no Stata required)
│   ├── test_etwfe.jl            # 63 ETWFE-PPML unit, DGP, aggregation & integration tests (no Stata required)
│   ├── test_esttab.jl           # 89 tests for lincom, wald_test, esttab, esttab_panels, all formats
│   └── validate_vs_stata.jl     # Live 15-scenario 1-to-1 numerical validator against Stata 19
├── run.jl                       # Simple CLI entrypoint for .csv / .dta
├── ppml.jl                      # Backward-compatible include stub
└── report.jl                    # Backward-compatible include stub
```

**Core math dependencies:** Only Julia standard libraries (`LinearAlgebra`, `Printf`, `Statistics`, `Random`).  
**Front-end dependencies (in `Project.toml`):** `CSV`, `DataFrames`, `ReadStatTables`, `StatsModels`.  
**Cross-platform note:** `lgamma` and `erfc` are called via `Base.Math.libm`, so the package works identically on Windows, Linux, and macOS.

---

## 3. Quick Start & Setup

### First-time setup (once per machine)

```powershell
cd Z:\RESEARCH\Julia\PPML
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

### Always start Julia with multi-threading

```powershell
julia --project=. -t auto
```

### Loading the module in any script

```julia
using Pkg
Pkg.activate(raw"Z:\RESEARCH\Julia\PPML"; io = devnull)

using CSV, DataFrames, ReadStatTables, StatsModels
include(raw"Z:\RESEARCH\Julia\PPML\src\PPML.jl")
using .PPML
```

### Quick CLI run

```powershell
julia --project=. -t auto run.jl test_data.csv
# Also supports Stata .dta files:
julia --project=. -t auto run.jl mydata.dta
```

---

## 4. Stata → Julia Cheat Sheet

| Stata | Julia (`using .PPML`) |
| :--- | :--- |
| `ppmlhdfe y x1 x2, a(et it pair) vce(cl pair)` | `res = ppmlhdfe(df, :y, [:x1, :x2]; absorb="et it pair", cluster=:pair)` |
| `ppmlhdfe y x1 x2, a(i#t j#t i#j) vce(cl i#j)` | `res = ppmlhdfe(df, :y, [:x1, :x2]; absorb="i#t j#t i#j", cluster="i#j")` |
| `ppmlhdfe y x1 x2, a(i j) vce(cl i j)` | `res = ppmlhdfe(df, :y, [:x1, :x2]; absorb="i j", cluster=[:i, :j])` |
| `ppmlhdfe y x1 x2, a(i##c.t j) vce(cl i)` | `res = ppmlhdfe(df, :y, [:x1, :x2]; absorb="i##c.t j", cluster=:i)` |
| `ppmlhdfe y x1 x2, a(i j i#c.t) vce(cl i)` | `res = ppmlhdfe(df, :y, [:x1, :x2]; absorb="i j i#c.t", cluster=:i)` |
| `ppmlhdfe y x1 x2, a(i##c.(t1 t2))` | `res = ppmlhdfe(df, :y, [:x1, :x2]; absorb="i##c.(t1 t2)")` |
| `ppmlhdfe y x1 x2, a(et it) [pw=w]` | `ppmlhdfe(df, :y, [:x1, :x2]; absorb="et it", weights=:w, weight_type=:pweight)` |
| `ppmlhdfe y x1 x2, a(et it) [fw=w]` | `ppmlhdfe(df, :y, [:x1, :x2]; absorb="et it", weights=:w, weight_type=:fweight)` |
| `ppmlhdfe y x1 x2, a(et it) offset(off)` | `ppmlhdfe(df, :y, [:x1, :x2]; absorb="et it", offset=:off)` |
| `ppmlhdfe y x1 x2, a(et it) exposure(exp_v)` | `ppmlhdfe(df, :y, [:x1, :x2]; absorb="et it", exposure=:exp_v)` |
| `ppmlhdfe y x1 x2` *(noabsorb)* | `ppmlhdfe(df, :y, [:x1, :x2]; absorb=nothing)` |
| `ppmlhdfe y, a(et it pair)` *(k=0)* | `ppmlhdfe(df, :y, Symbol[]; absorb="et it pair")` |
| `ppmlhdfe y x1 x2, a(et it) tol(1e-10) d` | `ppmlhdfe(df, :y, [:x1, :x2]; absorb="et it", tolerance=1e-10, d=true)` |
| `ppmlhdfe y x1 x2, a(et it, savefe) d` | `ppmlhdfe(df, :y, [:x1, :x2]; absorb="et it", d=true, savefe=true)` |
| `ppmlhdfe ..., sep(fe simplex ir mu)` | `ppmlhdfe(...; separation=[:fe, :simplex, :relu, :mu])` |
| `ppmlhdfe ..., keepsingletons` | `ppmlhdfe(...; keepsingletons=true)` |
| `ppmlhdfe ..., eform` / `irr` | `print_results(res; eform=true)` |
| `ppmlhdfe ..., guess(ols)` | `ppmlhdfe(...; guess=:ols)` |
| `ppmlhdfe ..., tagsep(sep) zvar(z)` | `res = ppmlhdfe(...; tagsep=true)` → `res.tagsep`, `res.zvar` |
| `reghdfe y x1 x2, a(et it pair) vce(cl pair)` | `res = reghdfe(df, :y, [:x1, :x2]; absorb="et it pair", cluster=:pair)` |
| `reghdfe y x1 x2, a(et it) vce(robust)` | `res = reghdfe(df, :y, [:x1, :x2]; absorb="et it", vce=:robust)` |
| `reghdfe y x1 x2 [aw=w], a(et it)` | `res = reghdfe(df, :y, [:x1, :x2]; absorb="et it", weights=:w, weight_type=:aweight)` |
| `reghdfe y x1 x2 [pw=w], a(et it)` | `res = reghdfe(df, :y, [:x1, :x2]; absorb="et it", weights=:w, weight_type=:pweight)` |
| `reghdfe y x1 x2 [fw=fw], a(et it) vce(cl pair)` | `res = reghdfe(df, :y, [:x1, :x2]; absorb="et it", weights=:fw, weight_type=:fweight, cluster=:pair)` |
| `reghdfe y x1 x2, a(i##c.t j) vce(cl i)` | `res = reghdfe(df, :y, [:x1, :x2]; absorb="i##c.t j", cluster=:i)` |
| `reghdfe y x1 x2, noabsorb vce(cl pair)` | `res = reghdfe(df, :y, [:x1, :x2]; cluster=:pair)` |
| `jwdid y, ivar(pair) tvar(yr) gvar(g) fevar(exp#yr imp#yr) method(ppmlhdfe) cluster(pair)` | `res = etwfe_ppml(df, :y; exporter=:exp, importer=:imp, tvar=:yr, gvar=:g)` |
| `jwdid y, ..., never` | `res = etwfe_ppml(df, :y; ..., control=:never)` |
| `estat simple, scale(index)` / `scale(response)` | `aggregate(res, :simple; scale=:log)` / `scale=:level` |
| `estat event, scale(index) pretrend` | `aggregate(res, :event; scale=:log)` *(includes `pretrend_test`)* |
| `estat group, scale(index)` / `estat calendar, scale(index)` | `aggregate(res, :group)` / `aggregate(res, :calendar)` |
| `predict mu, mu` *(or `eta`, `xb`, `d`, `stdp`, `deviance`, `response`, `pearson`, `anscombe`, `scores`, `working`)* | `predict(res, :mu)` *(after `reghdfe`: `:xbd`, `:xb`, `:d`, `:residuals`, `:stdp`)* |
| `lincom d_2224 + dchn_2224` | `lincom(res, "d_2224 + dchn_2224"; label="...")` |
| `test x1 x2 x3` | `wald_test(res, [:x1, :x2, :x3])` |
| `ppml_fe_bias y x1 x2, i(i) j(j) t(t) lambda(mu) beta(b)` | `ppml_fe_bias(df, res; i=:i, j=:j, t=:t)` |
| `ppml_fe_bias ..., exact` / `approx` / `twoway` | `ppml_fe_bias(df, res; i=:i, j=:j, t=:t, exact=true)` *(or `approx=true`, `twoway=true`)* |
| `eststo m1: ppmlhdfe ...` | `store = EstStore(); eststo!(store, res; name="m1")` |
| `esttab m1 m2, se b(4) se(4) pr2` | `esttab(store; b_digits=4, se_digits=4, stats=[:N, :pr2])` |
| `esttab m1 m2 using t.tex, booktabs fragment` | `esttab(store; using_file="t.tex", booktabs=true, fragment=true)` |
| `esttab m1 m2 using t.csv, plain` | `esttab(store; using_file="t.csv", plain=true)` |
| `esttab m1 m2 using t.rtf, se pr2` | `esttab(store; using_file="t.rtf", stats=[:N, :pr2])` |

---

## 5. Core API Reference

### 5.1 `ppmlhdfe`

Three overloads are exported:

1. **DataFrame column-name API** (recommended when porting Stata `.do` files):
   ```julia
   ppmlhdfe(df::AbstractDataFrame, depvar::Symbol, xvars::Vector{Symbol} = Symbol[];
            absorb = nothing, cluster = nothing,
            offset = nothing, exposure = nothing,
            weights = nothing, weight_type = :none,
            guess = :simple, guess_var = nothing, kwargs...) -> PPMLResult
   ```
   - `absorb` accepts:
     - `nothing` / `[]` (`noabsorb`)
     - `Symbol` (`:pair`)
     - `Vector` of `Symbol`s or `Tuple`s (`[:et, :it, (:exp, :imp)]`)
     - **Stata-style string**: `"exp#year imp#year exp#imp"`, `"i.exp#i.year"`, `"country##c.year"`, `"country#c.year"`, `"country##c.(t1 t2)"`, `"myfe=exp#year"`
     - `Vector{AbsorbTerm}`
   - `cluster` accepts:
     - `nothing` (heteroskedasticity-robust HC)
     - `Symbol` (`:pair`)
     - Stata-style string (`"exp#imp"` for interacted 1-way cluster, `"exp imp"` for 2-way clustering)
     - `Vector` / `Tuple` of `Symbol`s or `Tuple`s (`[:exp, :imp]` for 2-way clustering, `[(:exp, :year), :imp]` for mixed multi-way)
   - Missing values in any referenced column are automatically dropped (`dropmissing`, matching Stata's `marksample`).
   - If `weights` is passed with `weight_type == :none`, `:pweight` is assumed.

2. **`@formula` API** (via `StatsModels.jl`):
   ```julia
   ppmlhdfe(df::AbstractDataFrame, f::StatsModels.FormulaTerm;
            absorb = nothing, cluster = nothing, kwargs...) -> PPMLResult
   ```
   - Supports `fe(col)`, interacted FEs `fe(exp)&fe(year)`, slope-only FEs `fe(country)&time`, categorical dummies & continuous interactions (`StatsModels`), and/or an explicit `absorb = "..."` keyword.
   - Note: For **intercept + slope** (`i.country##c.time`), pass `absorb = "country##c.time"` or `fe(country) + fe(country)&time`.

3. **Matrix API** (zero `DataFrames` overhead):
   ```julia
   ppmlhdfe(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
            absorb_terms::Vector{AbsorbTerm} = AbsorbTerm[]; kwargs...) -> PPMLResult
   ```
   Also available: legacy wrapper `ppml(y, X, fe_columns; cluster=nothing, tol=1e-8, maxit=200, verbose=false)` returning a `NamedTuple`.

#### All Core Keyword Arguments & Defaults

| Keyword | Default | Description |
| :--- | :--- | :--- |
| `separation` | `[:fe, :simplex, :relu]` | Any subset of `[:fe, :simplex, :relu, :mu]` (`:ir` is an alias for `:relu`). Pass `Symbol[]` to disable. |
| `keepsingletons` | `false` | Set `true` to keep singleton FE groups (not recommended for PPML). |
| `guess` | `:simple` | Initial $\mu$ rule: `:simple` (`0.5*(y + ȳ)`), `:ols` (`log(y + ȳ/100)` FE-OLS), or `:variable` (requires `guess_var`). |
| `tolerance` | `1e-8` | IRLS relative deviance convergence tolerance. |
| `itolerance` | `-1.0` | Target HDFE inner tolerance (`-1.0` uses `1e-9` capped at `max(1e-12, min(itolerance, 0.1*tolerance))`). |
| `maxiter` | `10_000` | Maximum IRLS (and inner HDFE) iterations. |
| `standardize_data` | `true` | Standardizes `y` and `X` by their sample SDs (clamped at `≥ 1e-3`) before solving, then rescales back. |
| `remove_collinear` | `true` | Drops collinear variables via `reghdfe_rmcoll` before and after separation trimming. |
| `use_exact_solver` | `false` | Always use pivoted QR instead of `fastsolve_ls` early in IRLS. |
| `use_exact_partial` | `false` | Disable residual warm-starting across IRLS iterations. |
| `use_heuristic_tol` | `true` | Use cubic `predict_eps!` heuristic for switching to exact solver / tightening inner tol. |
| `use_step_halving` | `false` | Enable IRLS step-halving when deviance increases. |
| `transform` | `:symmetric_kaczmarz` | `:symmetric_kaczmarz` (default), `:kaczmarz`, or `:cimmino`. |
| `acceleration` | `:conjugate_gradient` | `:conjugate_gradient` (Hestenes–Stiefel), `:steepest_descent`, `:aitken`, `:hybrid`, or `:none`. |
| `dofadjustments` | `[:clusters, :pairwise, :continuous]` | Controls absorbed DoF calculation (`:firstpair` also supported). |
| `d` | `false` | Store centered sum of absorbed fixed effects in `res.d` (required for `predict(res, :d)`). |
| `savefe` | `false` | Recover individual FE (and slope) estimates into `res.fes` (`Dict{String, Matrix{Float64}}`). |
| `tagsep` | `false` | Diagnostic mode: run ReLU separation only and return `res.tagsep` (`BitVector`) & `res.zvar` (certificate of separation). |
| `log` | `false` | Print Stata-style per-iteration IRLS log. |
| `verbose` | `0` | `-1` silences notes/separation messages; `0` normal; `≥ 1` verbose diagnostics. |
| `mu_tol` / `simplex_tol` / `relu_tol` / `relu_zero_tol` | `1e-6` / `1e-12` / `1e-4` / `1e-8` | Separation tolerances matching `ppmlhdfe.mata`. |
| `simplex_maxiter` / `relu_maxiter` | `1000` / `100` | Iteration caps for Simplex and ReLU separation. |
| `relu_strict` / `relu_accelerate` | `false` / `false` | Throw on ReLU non-convergence / enable stuck-convergence weighting acceleration. |

---

### 5.1b `reghdfe`

Native linear High-Dimensional Fixed Effects regression reusing the same `reghdfe5.mata` engine as `ppmlhdfe` (plus `reghdfe` v6's `report_constant`-aware CGM PSD repair). Three overloads are exported:

```julia
# 1. DataFrame column-name API
reghdfe(df::AbstractDataFrame, depvar::Symbol, xvars::Vector{Symbol} = Symbol[];
        absorb = nothing, cluster = nothing, vce = nothing,
        weights = nothing, weight_type = :none,
        keepsingletons = false, tolerance = 1e-8, maxiter = 10_000,
        d = false, savefe = false, kwargs...) -> RegHDFEResult

# 2. @formula API
reghdfe(df::AbstractDataFrame, f::StatsModels.FormulaTerm;
        absorb = nothing, cluster = nothing, kwargs...) -> RegHDFEResult

# 3. Matrix API
reghdfe(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
        absorb_terms::Vector{AbsorbTerm} = AbsorbTerm[]; kwargs...) -> RegHDFEResult
```

- **Finite-sample VCE adjustments (exact `reghdfe` formulas):**
  - `:unadjusted` (default when unweighted and no `cluster`) and `:robust` (`HC1`): $q = \frac{N}{N - \text{df}_a - \text{df}_m}$.
  - `:cluster` (1-way or multi-way with CGM PSD fix): $q = \frac{N - 1}{N - \text{nested\_adj} - \text{df}_a - \text{df}_m} \cdot \frac{G}{G - 1}$, where `nested_adj = (df_a_nested > 0 ? 1 : 0)` and $\text{df}_r = \min(N - \text{df}_a - \text{df}_m, G - 1)$.
  - `:pweight` automatically upgrades `:unadjusted` to `:robust` (matching `reghdfe5.mata`).
- **Slope-only FEs (`absorb = "i.id#c.t"`):** When no absorbed term includes an intercept, `has_intercept = false` and no `_cons` row is reported (matching Stata `reghdfe`).
- **Inference:** Uses Student-$t(\text{df}_r)$ for `print_results`, `lincom`, and `esttab`, and $F(\text{df}_m, \text{df}_r)$ for `Prob > F` and `wald_test`.

---

### 5.1c `etwfe_ppml` & `aggregate`

Heterogeneity-robust staggered Difference-in-Differences inside structural three-way gravity (or generic panel) PPML, adapting **Wooldridge (2023)** and **Nagengast & Yotov (2025, *AEJ: Applied Economics* 17(1): 271–296)**, and matching Stata's `jwdid` v2.21 (`method(ppmlhdfe)`) / `jwdid_estat` v2.3:

```julia
# Structural gravity (auto-absorbs exp#year, imp#year, exp#imp; clusters by exp#imp)
res = etwfe_ppml(df, :trade;
    exporter     = :exp,
    importer     = :imp,
    tvar         = :year,
    gvar         = :first_rta,      # OR treat = :rta (binary 0/1)
    control      = :notyet,         # :notyet (default) | :never (estimates leads + pre-trend Wald test)
    anticipation = 0,               # 0 = none (ref_event = -gap); 1 = 1 gap early (ref_event = -2*gap)
    reversals    = :error,          # :error | :absorbing | :first_spell
    controls     = Symbol[],        # linear controls (not interacted with D_{g,s})
    het_controls = Symbol[],        # Wooldridge (2023) cell-demeaned interactions D_{g,s}*(x - x̄_{g,s})
    tolerance    = 1e-8,            # plus any ppmlhdfe kwargs (keepsingletons, weights, offset, etc.)
) -> ETWFEResult

# Generic panel mode (matches Stata jwdid default FEs ivar + tvar, clustered by ivar)
res_p = etwfe_ppml(df, :y; ivar = :id, tvar = :year, gvar = :cohort, control = :never)

# Aggregations with analytical delta-method SEs (full clustered vcov)
agg_simple = aggregate(res, :simple;   scale = :log,        weights = :obs)
agg_event  = aggregate(res, :event;    scale = :log,        weights = :obs, window = (-4, 6))
agg_group  = aggregate(res, :group;    scale = :pct_of_avg, weights = :obs)
agg_cal    = aggregate(res, :calendar; scale = :avg_pct,    weights = :baseline_trade)
agg_cells  = aggregate(res, :cell;     scale = :level,      weights = :obs)

print_results(res)             # Summary + :simple ATT + pre-trend test
print_results(agg_event)       # Stata estat-style table
edf = to_dataframe(agg_event)  # Tidy DataFrame for plotting / CSV export
cdf = to_dataframe(res)        # Cell-level ATT(g,t) table
```

- **Scales:** `:log` (default, linear index $\sum w_{gs}\delta_{gs}$, matches `jwdid` `scale(index)`), `:pct_of_avg` ($\exp(\sum w_{gs}\delta_{gs}) - 1$), `:avg_pct` ($\sum w_{gs}(\exp(\delta_{gs}) - 1)$, avoids Jensen's inequality under heterogeneity), and `:level` (additive ASF $\mathbb{E}[\mu(1) - \mu(0)]$, matches `jwdid` `scale(response)`). Pass `pct100 = true` to report percentage points (`45.2` vs `0.452`).
- **Weights:** `:obs` (default), `:equal`, `:cohort_equal`, `:baseline_trade` ($\sum \hat{\mu}_i^{(0)}$), or a custom `Dict((g,s) => w)` / `Vector`.
- **Singletons parity with `jwdid`:** `etwfe_ppml` defaults to `keepsingletons = false` (standard gravity practice); pass `keepsingletons = true` for exact sample match with Stata's `jwdid`.
- **Note on `anticipation` convention:** `anticipation = 0` means no anticipation (omitted reference period is `e = -gap`), matching Stata `jwdid`'s default `anticipation(1)`.
- **Interoperability:** `lincom(res, ...)` and `wald_test(res, ...)` work directly on `ETWFEResult` (`res.ppml`), and `ETWFEResult` / `ETWFEAgg` can be passed straight into `EstStore` and `esttab(...)`.

---

### 5.2 `predict`

```julia
predict(res::PPMLResult, what::Symbol = :mu; X_new = nothing) -> Vector{Float64}
predict(res::RegHDFEResult, what::Symbol = :xbd; X_new = nothing) -> Vector{Float64}
```

For `RegHDFEResult`, supported `what` modes are `:xbd` (default, `xb + d`), `:xb` (supports `X_new`), `:d` (requires `d = true`), `:residuals` (aliases `:resid`, `:response`), and `:stdp` (supports `X_new`).

For `PPMLResult`:

| `what` | Formula / Meaning | Requires `d = true`? |
| :--- | :--- | :---: |
| `:mu` *(default)* | $\exp(x\hat{\beta} + \hat{d} + \text{offset})$ | Uses stored `res.eta`/`res.mu` if `d` omitted |
| `:eta` / `:xbd` | $x\hat{\beta} + \hat{d} + \text{offset}$ | Same as above |
| `:xb` | $x\hat{\beta} + \text{cons}$ (supports `X_new`) | No |
| `:stdp` | $\sqrt{\operatorname{diag}(X_1 \hat{V} X_1')}$ (supports `X_new`) | No |
| `:d` | Centered sum of absorbed fixed effects $\hat{d}$ | **Yes** |
| `:deviance` | $2\,[y>0 ? (\mu - y + y\ln(y/\mu)) : \mu]$ | No |
| `:response` / `:scores` | $y - \mu$ | No |
| `:pearson` | $(y - \mu)/\sqrt{\mu}$ | No |
| `:anscombe` | $1.5\,(y^{2/3} - \mu^{2/3})/\mu^{1/6}$ | No |
| `:working` | $(y - \mu)/\mu$ | No |

> **Tip:** `predict(res, ...)` returns a vector of length `res.n_rows` aligned to `res.sample` (the indices into the input DataFrame after dropping missings, singletons, and separated observations). To write back to the original DataFrame:
> ```julia
> df.mu_hat = Vector{Union{Missing, Float64}}(missing, nrow(df))
> df.mu_hat[res.sample] = predict(res, :mu)
> ```

---

### 5.3 `lincom` & `wald_test`

All three result types (`PPMLResult`, `BiasResult`, and `RegHDFEResult`) are supported using the **full variance-covariance matrix** `vcov`:

- For `PPMLResult` and `BiasResult`: uses normal `z` intervals/p-values and `Wald chi2(df)`.
- For `RegHDFEResult`: uses Student-$t(\text{df}_r)$ intervals/p-values and `F(df, df_r)` (matching Stata `lincom` and `test` after `reghdfe`).

```julia
# Linear combination hypothesis test H₀: L'β = rhs (label supported on both forms)
lincom(res, "d_2224 + dchn_2224")
lincom(res, "d_2224 + dchn_2224"; label = "Net CHN Effect")
lincom(res, "2*x1 - 0.5*x3"; rhs = 0.0, level = 95.0, eform = false)
lincom(res, "x1 / 2 + 1e-2*x2")
lincom(res, [:d_2224 => 1.0, :dchn_2224 => 1.0]; label = "Net CHN Effect")

# Joint Wald test H₀: Rβ = q
wald_test(res, [:d_0809, :d_1011, :d_1821])            # H₀: all listed = 0
wald_test(res, R_matrix, q_vector; label = "custom")  # general linear restriction
```

Returns `LincomResult` (`.estimate`, `.se`, `.z`, `.p`, `.ci_lo`, `.ci_hi`, `.level`, `.eform`, `.rhs`, `.df`) or `WaldResult` (`.label`, `.chi2`, `.df`, `.p`, `.fstat`, `.df_resid`). Both can be passed directly into `esttab(...; addrows = [...])`!

---

### 5.4 `ppml_fe_bias`

Implements Weidner & Zylkin (2021) analytical incidental-parameter bias and leverage-adjusted cluster-robust SE corrections for 2-way and 3-way gravity models:

```julia
# Convenience overload directly from a PPMLResult (extracts y, X, mu, beta on res.sample)
ppml_fe_bias(df::AbstractDataFrame, res::PPMLResult;
             i::Symbol, j::Symbol, t::Union{Nothing, Symbol} = nothing,
             twoway = false, approx = nothing, exact = false,
             nosterr = false, inv_method = :newton, tolerance = 1e-10) -> BiasResult

# Column-name overload matching Stata's syntax
ppml_fe_bias(df::AbstractDataFrame, depvar::Symbol, xvars::Vector{Symbol};
             i::Symbol, j::Symbol, t = nothing, lambda::Symbol,
             beta = nothing, twoway = false, kwargs...) -> BiasResult

# Matrix overload
ppml_fe_bias(y, X, i, j, t, lambda; beta = nothing, twoway = false, kwargs...) -> BiasResult
```

- **Unweighted only:** Like Stata's `ppml_fe_bias.ado`, `ppml_fe_bias` targets standard **unweighted** 2-way/3-way gravity PPML (not `pweight`/`aweight`/`fweight`-weighted PPML). Calling `ppml_fe_bias(df, res; ...)` on a weighted `PPMLResult` (`res.weight_type != :none`) emits a warning and applies the unweighted Weidner–Zylkin (2021) formulas.
- **Auto `approx` rule (3-way):** Automatically enables `approx = true` when $N_i T + N_j T > 1500$, unless `exact = true` or `approx = false` is explicitly set (matches `ppml_fe_bias.ado`).
- **`twoway = true`:** Two-way gravity model (`i#t`, `j#t` FEs) — bias is `0`, adjusts cluster-robust (or robust when `T = 1`) SEs via exact block-by-`t` inversion.
- **`inv_method`:** `:newton` (default, Pan–Schreiber Newton–Schultz 30 iters, `1e-12`, matches Stata's `rm_newtinv`) or `:pinv` (SVD Moore–Penrose).

---

### 5.5 `print_results` & `print_bias_results`

```julia
print_results(res; eform = false, irr = false, level = 95.0, io = stdout)
print_bias_results(br; io = stdout)
```

Prints Stata-identical single-model console output (header, deviance, log pseudolikelihood, Pseudo $R^2$, Wald $\chi^2$, dropped singletons/separated, cluster banner, coefficient table with `Robust std. err.`, `z`, `P>|z|`, CI, `(omitted)` rows, and absorbed DoF table; or the 4 `frmttable`-style `ppml_fe_bias` layouts).

---

### 5.6 `esttab` & Multi-Model Tables

#### Storing models (`EstStore` workflow)

```julia
store = EstStore()
eststo!(store, m1; name = "Base")
eststo!(store, m2; name = "Eq. 7")
eststo!(store, m3; name = "Drop CHN")
# Replace an existing slot by reusing its name:
eststo!(store, m2_new; name = "Eq. 7")
# Clear all stored models:
estclear!(store)
```

#### Calling `esttab`

```julia
tbl = esttab(models_or_store;
    title        = "",
    panel_label  = "",
    mtitles      = nothing,            # Vector{String}, defaults to depvar (or store names)
    mgroups      = nothing,            # e.g. ["All VA" => 1:2, "Strategic" => 3:4]
    show_depvars = nothing,            # auto: true when mtitles omitted
    numbers      = true,               # (1), (2), ... (auto false when plain=true)
    keep         = nothing,            # Symbol/String/Regex or Vector
    drop         = nothing,            # Symbol/String/Regex or Vector
    order        = nothing,            # front-order variables; _cons always defaults to end
    rename       = nothing,            # e.g. [:x1_alt => :x1] to align across models
    coeflabels   = nothing,            # Dict("x1" => "Geo. Dist. × (2022–24)")
    noconstant   = false,
    label        = false,              # true maps _cons -> "Constant" & uses long stat labels
    b_digits     = 4,
    se_digits    = 4,
    aux          = :se,                # :se | :z | :t | :p | :ci | :none
    brackets     = :paren,             # :paren | :square | :none
    layout       = :stacked,           # :stacked | :wide
    gaps         = true,               # blank gap between variables (auto false if nogaps/plain/wide)
    nogaps       = false,
    star         = true,
    starlevels   = ["*" => 0.05, "**" => 0.01, "***" => 0.001],  # Stata esttab default; for economics journals pass ["*"=>0.10, "**"=>0.05, "***"=>0.01]
    eform        = false,              # Bool or Vector{Bool} (per-column!)
    level        = 95.0,
    leading_zero = true,               # 0.0622*** (false -> .0622***)
    plus_sign    = false,              # true -> +0.0622***
    plain        = false,              # Stata plain mode (no stars/parens/gaps/notes, adds b/se row)
    addrows      = nothing,            # ["Label" => [val1, val2, ...]] (supports LincomResult, WaldResult, Real, String, nothing)
    fe_rows      = nothing,            # nothing | :auto | ["Exporter-Year FE" => :exp_yr_id, ...]
    stats        = [:N, :r2_p],        # also :r2, :ar2/:r2_a, :r2_within, :r2_a_within, :rmse, :rss, :F, :p_F, :N_clust, :ll, :ll_0, :deviance, :chi2, :p_chi2, :df_a, :df_resid, :num_singletons, :num_separated, :iterations, :vcetype, :cluster
    noobs        = false,
    stat_labels  = nothing,            # Dict(:N_clust => "Pairs")
    stat_digits  = nothing,            # Dict(:r2_p => 4, :ll => 1)
    notes        = nothing,            # nothing -> auto Stata note & star legend; pass Vector{String} to override
    nonotes      = false,
    using_file   = nothing,            # auto-detects format from extension
    format       = nothing,            # :fixed/:text | :tab/:tsv | :csv | :scsv | :tex | :booktabs | :rtf | :html | :md
    booktabs     = false,              # true switches .tex output to \toprule/\midrule/\addlinespace/\bottomrule
    fragment     = false,              # LaTeX/RTF/HTML body only (for \input{})
    page         = false,              # standalone LaTeX (\documentclass) or HTML (<html><body>)
    scsv         = false,              # semicolon-delimited CSV
    csv_mode     = :formatted,         # :formatted (Stata ="...") | :numeric (tidy long numeric CSV)
    io           = stdout,
    print_output = true,
) -> RegTable
```

**Re-exporting the same `RegTable` to multiple files without re-estimating:**
```julia
esttab(tbl; using_file = "Table7.tex", booktabs = true)
esttab(tbl; using_file = "Table7_frag.tex", booktabs = true, fragment = true)
esttab(tbl; using_file = "Table7.rtf")
esttab(tbl; using_file = "Table7.csv")
esttab(tbl; using_file = "Table7.tsv")
esttab(tbl; using_file = "Table7.html")
esttab(tbl; using_file = "Table7.md")
esttab(tbl; using_file = "Table7_tidy.csv", csv_mode = :numeric)
```

**Stacking multiple panels vertically (`esttab_panels`):**
```julia
esttab_panels([tbl_a, tbl_b];
              title = "Table 7. Main Results and Sensitivity",
              notes = ["Clustered SEs in parentheses.", "* p<0.05, ** p<0.01, *** p<0.001."],
              using_file = "Table7_panels.tex",
              booktabs = true)
```

---

### 5.7 Return Structs

**`PPMLResult`** (mirrors Stata's `e()` scalars, matrices, and macros):
- Coefficients & VCV: `.varnames` (ends with `"_cons"`), `.coef`, `.se`, `.vcov`, `.omitted`, `.cons`, `.se_cons`
- Sample & Fit: `.depvar`, `.nobs` (`e(N)`), `.n_rows`, `.n_full`, `.num_singletons`, `.num_separated`, `.separation_counts` (`Dict(:fe, :simplex, :relu, :mu)`), `.rank`, `.df_m`, `.df_resid` (`e(df)`), `.deviance`, `.ll`, `.ll_0`, `.r2_p`, `.chi2`
- Clustering & DoF: `.vcetype`, `.clustervars`, `.n_clustervars`, `.n_clust_list`, `.n_clust`, `.psd_fixed`, `.absvars`, `.extended_absvars`, `.dof` (`Vector{DoFRow}`), `.df_a`, `.df_a_initial`, `.df_a_redundant`, `.df_a_nested`, `.noabsorb`
- Convergence & Post-estimation data: `.iterations` (`e(ic)`), `.subiterations` (`e(ic2)`), `.converged`, `.tolerance`, `.sample` (indices in original input), `.y`, `.X`, `.offset`, `.true_w`, `.eta`, `.mu`, `.d`, `.fes`, `.tagsep`, `.zvar`

**`RegHDFEResult`** (mirrors Stata's `reghdfe` `e()` scalars, matrices, and macros):
- Coefficients & VCV: `.varnames` (ends with `"_cons"` when `has_intercept == true`), `.coef`, `.se`, `.vcov`, `.omitted`, `.cons`, `.se_cons`, `.has_intercept`
- Sample & Fit: `.depvar`, `.nobs` (`e(N)`), `.n_rows`, `.n_full`, `.num_singletons`, `.rank`, `.df_m`, `.df_resid` (`e(df_r)`), `.r2`, `.r2_a`, `.r2_within`, `.r2_a_within`, `.rss`, `.tss`, `.tss_within`, `.rmse`, `.F`, `.ll`, `.ll_0`
- VCE, Clustering & DoF: `.vcetype` (`:unadjusted`/`:robust`/`:cluster`), `.clustervars`, `.n_clustervars`, `.n_clust_list`, `.n_clust`, `.psd_fixed`, `.absvars`, `.extended_absvars`, `.dof`, `.df_a`, `.df_a_initial`, `.df_a_redundant`, `.df_a_nested`, `.noabsorb`
- Weights & Post-estimation data: `.weight_type`, `.weight_var`, `.iterations`, `.converged`, `.tolerance`, `.sample`, `.y`, `.X`, `.true_w`, `.resid`, `.xb`, `.d`, `.fes`

**`BiasResult`**:
- `.depvar`, `.xvars`, `.i_name`, `.j_name`, `.t_name`, `.twoway`, `.approx`, `.nosterr`, `.inv_method`
- `.beta`, `.bias`, `.adj_beta`, `.orig_se`, `.se`, `.vcov`, `.orig_vcov`
- Intermediate objects: `.W`, `.B`, `.D`, `.B1`, `.B2`, `.D1`, `.D2`
- Dimensions: `.n_obs`, `.n_panels`, `.n_i`, `.n_j`, `.n_t`

---

## 6. Use Cases & Copy-Paste Recipes

### Case 1: Three-Way Structural Gravity (DataFrame API)
```julia
using Pkg; Pkg.activate(raw"Z:\RESEARCH\Julia\PPML"; io = devnull)
using CSV, DataFrames
include(raw"Z:\RESEARCH\Julia\PPML\src\PPML.jl"); using .PPML

df = CSV.read("test_data.csv", DataFrame)
res = ppmlhdfe(df, :y, [:x1, :x2, :x3];
               absorb  = "et it pair",
               cluster = :pair,
               d       = true)
print_results(res)
```

### Case 2: `@formula` API with Interactions & Fixed Effects
```julia
using StatsModels

res = ppmlhdfe(df, @formula(y ~ x1 + x2 + x3 + fe(et) + fe(it) + fe(pair));
               cluster = :pair)

# With interacted fixed effects:
res2 = ppmlhdfe(grav_df, @formula(trade ~ fta + fe(exp)&fe(year) + fe(imp)&fe(year) + fe(exp)&fe(imp));
                cluster = (:exp, :imp))
```

### Case 3: Absorbed Continuous Slopes (`i.id##c.t` and `i.id#c.t`)
```julia
# Entity FE + entity-specific linear time trend:
res_both = ppmlhdfe(df, :y, [:x1, :x2]; absorb = "id##c.t dest", cluster = :id, savefe = true)
# res_both.fes["id"] is an N × 2 matrix: [intercept, slope]

# Separate intercept and slope terms (equivalent fit):
res_sep = ppmlhdfe(df, :y, [:x1, :x2]; absorb = "id dest id#c.t", cluster = :id)

# Multiple heterogeneous slopes:
res_multi = ppmlhdfe(df, :y, [:x1]; absorb = "id##c.(t t2) dest", cluster = :id)
```

### Case 4: Handling Severe Separation & Inspecting Certificates (`tagsep`)
```julia
# Default runs [:fe, :simplex, :relu]
res = ppmlhdfe(df, :y, [:x1, :x2, :policy_dummy]; absorb = "exp#year imp#year", cluster = "exp#imp")
println("Singletons + FE-zero dropped: ", res.num_singletons)
println("Simplex/ReLU/mu dropped:      ", res.num_separated)
println("Breakdown by algorithm:       ", res.separation_counts)
println("Omitted collinear vars:       ", res.varnames[res.omitted])

# Diagnostic tagsep mode (does not run IRLS; identifies separated obs & certificate z)
diag = ppmlhdfe(df, :y, [:x1, :x2, :policy_dummy]; absorb = "exp#year imp#year", tagsep = true)
sep_rows = findall(diag.tagsep)
z_cert   = diag.zvar
```

### Case 5: Weights, Offset, Exposure & Multi-Way Clustering
```julia
# Probability weights (default if weight_type omitted)
r_pw = ppmlhdfe(df, :y, [:x1, :x2]; absorb = "i#t j#t", weights = :pw, weight_type = :pweight, cluster = "i#j")

# Frequency weights
r_fw = ppmlhdfe(df, :y, [:x1, :x2]; absorb = "i#t j#t", weights = :fw, weight_type = :fweight)

# Offset / exposure (mutually exclusive; exposure enters as ln(exposure) with coef fixed at 1)
r_off = ppmlhdfe(df, :y, [:x1, :x2]; absorb = "i#t j#t", offset = :log_pop, cluster = "i#j")
r_exp = ppmlhdfe(df, :y, [:x1, :x2]; absorb = "i#t j#t", exposure = :pop, cluster = "i#j")

# Two-way clustering (applies Cameron–Gelbach–Miller PSD repair automatically if needed)
r_2cl = ppmlhdfe(df, :y, [:x1, :x2]; absorb = "i j t", cluster = [:i, :j])
println("CGM PSD fix applied? ", r_2cl.psd_fixed)
```

### Case 6: `ppml_fe_bias` — Comparing Raw vs. Weidner–Zylkin Corrected Gravity
```julia
# Three-way gravity model (MUST pass d = true to keep exact mu/sample convenient)
r3 = ppmlhdfe(df, :trade, [:fta, :dist_post];
              absorb = "exp#year imp#year exp#imp",
              cluster = "exp#imp",
              tolerance = 1e-10, d = true)

# Exact or approximate WZ bias & SE correction (auto-picks approx if N_i*T + N_j*T > 1500)
br_ex = ppml_fe_bias(df, r3; i = :exp, j = :imp, t = :year, exact = true)
br_ap = ppml_fe_bias(df, r3; i = :exp, j = :imp, t = :year, approx = true)
print_bias_results(br_ex)

# Put Raw PPML and WZ Bias-Corrected side-by-side in one esttab table!
esttab([r3, br_ex];
       mtitles = ["Raw PPML", "WZ Bias-Corr"],
       stats   = [:N, :N_clust, :r2_p],
       using_file = "Table_WZ.tex", booktabs = true)

# Two-way gravity SE correction (no coefficient bias in 2-way models)
r2 = ppmlhdfe(df, :trade, [:fta, :ln_dist]; absorb = "exp#year imp#year", cluster = "exp#imp", d = true)
br2 = ppml_fe_bias(df, r2; i = :exp, j = :imp, t = :year, twoway = true)
print_bias_results(br2)
```

### Case 7: `lincom`, `wald_test`, and Publication Table Export (`esttab`)
```julia
m1 = ppmlhdfe(df, :va_3rd_all, X_EQ7; absorb = "exp_yr_id imp_yr_id dyad_id", cluster = :pair_undir_id)
m2 = ppmlhdfe(df, :va_3rd_all, X_EQ7_CHN; absorb = "exp_yr_id imp_yr_id dyad_id", cluster = :pair_undir_id)
lc = lincom(m2, "d_2224 + dchn_2224")
println(lc)  # lincom(d_2224 + dchn_2224): est = 0.062171*** (SE = 0.011423, z = 5.44, p = 0.00000, ...)

tbl = esttab([m1, m2];
    title      = "Table 7. China-as-Source Rerouting",
    mtitles    = ["Eq. 7 Base", "Chn-Src Interact"],
    mgroups    = ["Third-Country VA" => 1:2],
    keep       = [:d_1821, :d_2224, :dchn_1821, :dchn_2224, :cu_2224, :rw_2224],
    coeflabels = Dict("d_1821" => "Dist × (18–21)", "d_2224" => "Dist × (22–24)",
                      "dchn_2224" => "Dist × CHN Src × (22–24)"),
    addrows    = ["Net CHN Rerouting (lincom)" => [nothing, lc]],
    fe_rows    = ["Exporter-Year FE" => :exp_yr_id, "Importer-Year FE" => :imp_yr_id, "Pair FE" => :dyad_id],
    stats      = [:N, :N_clust, :r2_p],
    starlevels = ["*" => 0.10, "**" => 0.05, "***" => 0.01], # optional JIE/AER convention
    notes      = ["SEs clustered by undirected pair in parentheses.", "* p<0.10, ** p<0.05, *** p<0.01."],
    using_file = "Table7.tex",
    booktabs   = true,
)

# Also write Stata-exact Word RTF, Excel CSV, plain CSV, and tidy numeric CSV:
esttab(tbl; using_file = "Table7.rtf")
esttab(tbl; using_file = "Table7.csv")
esttab([m1, m2]; plain = true, mtitles = ["m1", "m2"], using_file = "Table7_plain.csv")
esttab(tbl; using_file = "Table7_numeric.csv", csv_mode = :numeric)
```

### Case 8: Extracting Incidence-Rate Ratios (`eform`) & Saving Fixed Effects (`savefe`)
```julia
res = ppmlhdfe(df, :y, [:x1, :x2, :x3]; absorb = "et it pair", cluster = :pair, d = true, savefe = true)
print_results(res; eform = true)

# Attach recovered FEs back to the DataFrame (aligned to res.sample)
df.fe_et = Vector{Union{Missing, Float64}}(missing, nrow(df))
df.fe_et[res.sample] = res.fes["et"][:, 1]
df.fe_sum = Vector{Union{Missing, Float64}}(missing, nrow(df))
df.fe_sum[res.sample] = predict(res, :d)
```

---

## 7. Replacing a Stata `.do` File (End-to-End Template)

```julia
using Pkg
Pkg.activate(raw"Z:\RESEARCH\Julia\PPML"; io = devnull)
using CSV, DataFrames, ReadStatTables, Printf
include(raw"Z:\RESEARCH\Julia\PPML\src\PPML.jl")
using .PPML

# 1. Load Stata .dta directly (read-only!)
data = DataFrame(readstat("panel_data.dta"))
data = data[coalesce.(data.in_sample .== 1, false), :]

# 2. Construct controls cleanly (use coalesce when columns may have missing)
# data.d_2224 = Float64.(data.dist) .* (data.year .>= 2022)

# 3. Optional tiny warm-up so JIT compile time is separated from estimation time
let n = 500
    w = DataFrame(y = rand(n) .+ 1.0, x1 = randn(n), e1 = rand(1:10, n), e2 = rand(1:10, n), cl = rand(1:15, n))
    ppmlhdfe(w, :y, [:x1]; absorb = "e1 e2", cluster = :cl, verbose = -1)
end

# 4. Estimate and store models
store = EstStore()
t_total = @elapsed begin
    for ycol in (:y_all, :y_strat)
        sub = data[coalesce.(data[!, ycol] .>= 0, false), :]
        m = ppmlhdfe(sub, ycol, [:x1, :x2, :x3];
                     absorb = "exp_yr_id imp_yr_id dyad_id",
                     cluster = :pair_undir_id,
                     tolerance = 1e-8, d = true, verbose = -1)
        eststo!(store, m; name = String(ycol))
    end
end
@printf("Estimated %d models in %.2f s\n", length(store), t_total)

# 5. Export Stata-identical outputs
tbl = esttab(store; stats = [:N, :N_clust, :r2_p], b_digits = 4, se_digits = 4)
esttab(tbl; using_file = "results.tex", booktabs = true)
esttab(tbl; using_file = "results.csv")
esttab(tbl; using_file = "results_tidy.csv", csv_mode = :numeric)
```

Run with:
```powershell
julia --project=Z:\RESEARCH\Julia\PPML -t auto my_replication.jl
```

---

## 8. Guide for AI Assistants & Porting Notes

When handing this repository to another AI platform (Claude, GPT, etc.) to translate or execute Stata `ppmlhdfe` scripts in Julia, include the following checklist:

1. **Always invoke Julia with `--project=<repo> -t auto`:** Multi-threading yields the ~9× speedup over Stata/BE. Without `-t auto`, Julia runs on 1 thread.
2. **Load the module with `include(".../src/PPML.jl"); using .PPML`:** Do not rely on global `Pkg` environments; activate `Z:\RESEARCH\Julia\PPML` first.
3. **Never write `if y >= 0` directly on `.dta` columns without `coalesce`:** Columns imported by `ReadStatTables.jl` may have element type `Union{Missing, Float64}`. Use `coalesce.(df.y .>= 0, false)` when filtering masks (`ppmlhdfe` itself calls `dropmissing` on all regression columns automatically).
4. **Watch Julia soft-scope in top-level scripts:** When looping in a script and incrementing a counter (`m_idx += 1`), wrap the loop in a `let m_idx = 0 ... end` block or a function (otherwise Julia throws `UndefVarError`).
5. **Do not shadow `Base.log` inside functions:** Pass `log = true/false` only as a keyword argument to `ppmlhdfe(...)`, not as a local variable name in user code that calls `log(...)`.
6. **Keep `tolerance` matched when comparing to Stata:** Stata's default is `1e-8`; for tight cross-checks on `deviance`, `chi2`, or `ppml_fe_bias`, pass `tolerance = 1e-10` or `1e-12` to both Stata and Julia.
7. **Do not confuse `predict(:d)` differences at loose `tol` with bugs:** Because Poisson deviance is quadratic near the optimum, at `tol = 1e-8` or `1e-10` individual FE sums `d`/`eta` can differ by $O(\sqrt{\text{tol}}) \approx 10^{-5}\text{–}10^{-4}$ even when $\hat{\beta}$, $\text{SE}$, and deviance agree to $10^{-9}$–$10^{-11}$ (this caveat is documented in Stata's own `ppmlhdfe.sthlp`).
8. **Use `esttab` defaults consciously:**
   - Default `starlevels` in `esttab` is Stata's `* 0.05, ** 0.01, *** 0.001`. For economics journals (AER, JIE, QJE, etc.) using 10%/5%/1%, **always pass** `starlevels = ["*" => 0.10, "**" => 0.05, "***" => 0.01]` explicitly.
   - Default `.csv` output is Stata's Excel-safe `="..."` format. Pass `plain = true` for standard quoted `"b/se"` CSV, or `csv_mode = :numeric` for tidy programmatic DataFrame parsing.
9. **Use `reghdfe(...)` for linear HDFE models & note `ppml_fe_bias` scope:** This package exports **both** `ppmlhdfe(...)` and native linear `reghdfe(...)` (with exact finite-sample linear VCE adjustments, Student-$t$ / $F$ inference, and `esttab` mixing). `ppml_fe_bias(...)` is **unweighted** (like Stata's `ppml_fe_bias.ado`).
10. **Windows `ccall` safety:** If extending this package with C math symbols, always specify `Base.Math.libm` (e.g. `ccall((:lgamma, Base.Math.libm), Float64, (Float64,), x)`) — bare `ccall(:lgamma, ...)` fails on Windows.
11. **Preserve read-only data directories:** When benchmarking or replicating a research folder, write all generated CSV/LaTeX/RTF/log files to a separate output or scratch folder.

---

## 9. Exact Parity Notes & Known Differences from Stata

1. **`num_singletons` vs. `num_separated` accounting:** Following Stata's `ppmlhdfe` (which passes `[iw=depvar]` to `reghdfe`), FE groups where $\sum y = 0$ are counted in `res.num_singletons`, while `res.num_separated` counts observations dropped by `simplex`, `relu`, and `mu`. The exact per-method breakdown is always available in `res.separation_counts` (`Dict(:fe, :simplex, :relu, :mu)`).
2. **`noabsorb` degrees of freedom:** Matches Stata's `ppmlhdfe` exactly (`df_a = 1`, `df_resid = N - k - 1`).
3. **`ppml_fe_bias` `nosterr + beta` table bugfix:** In Stata's `ppml_fe_bias.ado` v1.1 line 305 (`table == 3`), the `twoway` branch condition is accidentally inverted. Julia implements the mathematically correct formula (`adj_beta = beta - bias` for 3-way, `adj_beta = beta` for 2-way).
4. **`esttab` LaTeX & HTML whitespace:** All 9 Stata `esttab` formats match Stata 19's output: `fixed`, `tab`, `csv`, `csv plain`, and `rtf` (excluding the `\creatim` timestamp) are **exact byte-line matches**; `tex`, `booktabs`, `fragment`, and `html` match **100% structurally/token-by-token** (only harmless cosmetic padding spaces inside cells differ).
5. **1-core pruning (`prune = true`):** Initializes 1-core mobility-group metadata (`BipartiteGraph`) for two intercept-only FEs rather than performing full iterative graph reduction. In practice this rarely affects runtime because `symmetric_kaczmarz` + CG Hestenes–Stiefel is already very fast.
6. **`ppml_fe_bias` is unweighted:** Matching Stata's `ppml_fe_bias.ado`, it targets unweighted 2-way/3-way gravity PPML (not `pweight`/`aweight`/`fweight`-weighted PPML) and warns if passed a weighted `PPMLResult`.

---

## 10. Verification & Running the Test Suites

```powershell
cd Z:\RESEARCH\Julia\PPML

# 1. Core PPML unit & API tests (39 tests; no Stata needed)
julia --project=. -t auto test/runtests.jl

# 2. Native reghdfe & API polish tests (47 tests; no Stata needed)
julia --project=. -t auto test/test_reghdfe.jl

# 3. ETWFE-PPML tests (63 tests; no Stata needed)
julia --project=. -t auto test/test_etwfe.jl

# 4. lincom, wald_test & esttab format tests (89 tests; no Stata needed)
julia --project=. -t auto test/test_esttab.jl

# 5. Live 1-to-1 numerical validator against Stata 19 (15 ppmlhdfe/ppml_fe_bias scenarios)
julia --project=. -t auto test/validate_vs_stata.jl
```

All suites pass with exit code `0`:
- `test/runtests.jl`: **39 / 39 passed**
- `test/test_reghdfe.jl`: **47 / 47 passed**
- `test/test_etwfe.jl`: **63 / 63 passed**
- `test/test_esttab.jl`: **89 / 89 passed**
- `test/validate_vs_stata.jl`: **All 15 Stata 19 `ppmlhdfe`/`ppml_fe_bias` scenarios passed**
- Live 14-scenario Stata 19 `reghdfe` v6.13.1 parity check: **14 / 14 + post passed (`max_relerr` 1.8×10⁻¹² to 1.2×10⁻¹¹)**
- Live Stata 19 `jwdid` v2.21 (`method(ppmlhdfe)`) parity check (`:notyet` & `:never`, `simple`, `event`, `group`, `calendar`, `scale(index)` & `scale(response)`, and `pretrend`): **24 / 24 checks passed (`est_err` 9.1×10⁻¹⁵–2.95×10⁻⁹, `se_err` 5.4×10⁻¹²–3.35×10⁻⁹)**

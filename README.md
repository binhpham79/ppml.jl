# PPML.jl

**High-Dimensional Fixed Effects PPML (`ppmlhdfe`), Linear HDFE (`reghdfe`), Extended Three-Way Fixed Effects PPML (`etwfe_ppml`), Analytical Bias Correction (`ppml_fe_bias`), Post-Estimation (`predict`, `lincom`, `wald_test`), and Stata-Compatible Table Export (`esttab`) in Julia.**

A fast, exact, Stata-compatible Julia package designed as a one-stop replacement for Stata's `ppmlhdfe`, `reghdfe`, `ppml_fe_bias`, and `esttab` workflows. Core estimation math uses only the Julia standard library (`LinearAlgebra`, `Printf`, `Statistics`, `Random`), with lightweight front-end support for `DataFrames.jl`, `@formula` (`StatsModels.jl`), `CSV.jl`, and `ReadStatTables.jl`.

For full API documentation, recipes, and porting notes, see **[USER_MANUAL.md](USER_MANUAL.md)**.

---

## Key Features

- **`ppmlhdfe`** (mirroring Stata `ppmlhdfe` v2.3.3):
  - Multi-way categorical & interacted fixed effects (`"exp#year imp#year exp#imp"` or `@formula`)
  - Absorbed individual continuous slopes (`i.fe#c.z`, `i.fe##c.z`, `i.fe##c.(z1 z2)`)
  - Separation detection (`:fe`, `:simplex`, `:relu`/`:ir`, `:mu`) and `tagsep` certificates
  - Multi-way clustering ($Q$-way inclusion–exclusion) with Cameron–Gelbach–Miller (2011) PSD repair
  - Weights (`:fweight`, `:pweight`, `:aweight`), `offset`/`exposure`, `noabsorb`, FE-only ($k=0$), `d`, `savefe`, and `eform`/`irr`
  - All 11 `predict` modes (`:mu`, `:eta`, `:xbd`, `:xb`, `:stdp`, `:d`, `:deviance`, `:response`, `:pearson`, `:anscombe`, `:scores`, `:working`)
- **`reghdfe`** (mirroring Stata `reghdfe` v6.13 / `reghdfe5.mata`):
  - Exact linear finite-sample VCE adjustments (`:unadjusted`, `:robust`, 1-way & multi-way `:cluster` with `nested_adj` and `report_constant`-aware CGM PSD fix)
  - Weights (`:none`, `:aweight`, `:pweight`, `:fweight`), absorbed slopes (including slope-only FEs without `_cons`), `noabsorb`, `d`, `savefe`
  - Student-$t(\text{df}_r)$ inference, joint Wald $F(\text{df}_m, \text{df}_r)$ tests, $R^2$, Adj. $R^2$, Within $R^2$, Adj. Within $R^2$, Root MSE, `ll`, `ll_0`
- **`etwfe_ppml` & `aggregate`** (mirroring Wooldridge 2023; Nagengast & Yotov 2025; Stata `jwdid` v2.21 `method(ppmlhdfe)`):
  - Heterogeneity-robust staggered DiD in structural 3-way gravity (`exp#t`, `imp#t`, `exp#imp`, preserving domestic flows) or generic panels (`ivar`, `tvar`)
  - `:notyet` (default) and `:never` (pre-treatment leads + joint pre-trend Wald test), anticipation, auto-detected `gap` (handles 4-/5-year intervals), reversal handling (`:error`, `:absorbing`, `:first_spell`), upfront all-zero cell separation dropping, `controls`, and `het_controls`
  - Aggregations `:simple`, `:event`, `:group`, `:calendar`, `:cell` with delta-method SEs across `:log`, `:pct_of_avg`, `:avg_pct`, and `:level` (ASF) scales and `:obs`, `:equal`, `:cohort_equal`, `:baseline_trade`, and custom weights
- **`ppml_fe_bias`** (mirroring Stata `ppml_fe_bias` v1.1, Weidner & Zylkin 2021):
  - Targets standard **unweighted** 2-way and 3-way gravity PPML (warns if called on a weighted `PPMLResult`)
  - Exact and approximate (`approx`) 3-way bias & cluster-robust SE corrections, plus 2-way SE correction (`twoway = true`)
  - Pan–Schreiber Newton–Schultz generalized inverse (`:newton`) or SVD Moore–Penrose (`:pinv`)
- **`lincom` & `wald_test`**:
  - Works on `PPMLResult`, `RegHDFEResult`, and `BiasResult` using the full covariance matrix
  - Normal $z$/$\chi^2$ inference for `PPMLResult`/`BiasResult`; Student-$t$/$F$ inference for `RegHDFEResult`
- **`esttab` & `esttab_panels`** (mirroring Stata `esttab` v2.0.6, Ben Jann):
  - 9 Stata-compatible formats: `:fixed`/`.txt`, `:tab`/`.tsv`, `:csv` (Excel-safe `="..."`, `plain = true`, or tidy `csv_mode = :numeric`), `:scsv`, `:tex`, `:booktabs`, `:rtf` (Word), `:html`, `:md`
  - Defaults match Stata `esttab` (`starlevels = ["*" => 0.05, "**" => 0.01, "***" => 0.001]`). For economics journals (10%/5%/1%), pass `starlevels = ["*" => 0.10, "**" => 0.05, "***" => 0.01]`.

---

## Verified Speed & Accuracy vs. Stata 19

- **Real Gravity Panel Benchmark** (18 `ppmlhdfe` models + 2 `lincom` tests, $N = 115{,}092\text{–}116{,}640$, ~9,400 FEs, 3,240 clusters, `tol = 1e-8`, Windows workstation with 20 threads):
  - **Julia `PPML.jl` (`-t auto`):** `65.39 s` estimation (`101.03 s` incl. JIT warm-up & `.dta` load)
  - **Stata/BE 19.0:** `603.60 s` estimation (`606.63 s` incl. load)
  - **Speedup:** **9.23× faster** (7.4×–12.3× per model)
  - **Accuracy:** `max |Δb| = 4.69e-7`, `max |Δse| = 4.96e-8`, `max dev_relerr = 1.14e-9`, `N` & `N_clust` 18/18 exact.
- **Automated Stata 19 Validation:**
  - `ppmlhdfe` & `ppml_fe_bias`: **15 / 15 scenarios passed** (`test/validate_vs_stata.jl`)
  - `reghdfe` v6.13.1: **14 / 14 scenarios + `lincom`/`test` $F$ passed** (`max_relerr` `1.83e-12` to `1.20e-11`)
  - `etwfe_ppml` vs. Stata 19 `jwdid` v2.21 (`method(ppmlhdfe)`): **24 / 24 checks passed** (`est_err` `9.13e-15`–`2.95e-09`, `se_err` `5.37e-12`–`3.35e-09`)

---

## Installation

### From GitHub

```julia
using Pkg
Pkg.add(url = "https://github.com/<your-username>/PPML.jl")
using PPML
```

### From a Local Clone

```powershell
git clone https://github.com/<your-username>/PPML.jl.git
cd PPML.jl
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

Always launch Julia with **`-t auto`** to enable multi-threaded HDFE partialling out:

```powershell
julia --project=. -t auto
```

---

## Quick Start

```julia
using CSV, DataFrames, StatsModels, PPML

df = CSV.read("test_data.csv", DataFrame)

# 1. Three-way PPMLHDFE (Stata-style absorb string or @formula)
m_ppml = ppmlhdfe(df, :y, [:x1, :x2, :x3];
                  absorb  = "et it pair",
                  cluster = :pair,
                  d       = true)
print_results(m_ppml)

# 2. Native linear RegHDFE
m_ols = reghdfe(df, :y, [:x1, :x2, :x3];
                absorb  = "et it pair",
                cluster = :pair)
print_results(m_ols)

# 3. Linear combinations & joint Wald tests
lincom(m_ppml, "x1 + x2"; label = "Sum x1+x2")
wald_test(m_ols, [:x1, :x2])   # exact F-test for RegHDFEResult

# 4. Stata-compatible publication table export
tbl = esttab([m_ppml, m_ols];
    mtitles    = ["PPML", "OLS"],
    starlevels = ["*" => 0.10, "**" => 0.05, "***" => 0.01], # economics journal thresholds
    stats      = [:N, :N_clust, :r2_p, :r2, :r2_within, :rmse],
    using_file = "results.tex",
    booktabs   = true,
)
```

For `ppml_fe_bias` (unweighted 2-way/3-way gravity PPML), absorbed continuous slopes, separation diagnostics (`tagsep`), `esttab_panels`, and AI-assistant porting notes, see **[USER_MANUAL.md](USER_MANUAL.md)**.

### CLI Runner

```powershell
julia --project=. -t auto run.jl test_data.csv
# Also supports Stata .dta files:
julia --project=. -t auto run.jl mydata.dta
```

---

## Running the Test Suites

```powershell
# Core PPML unit & API tests (39 tests; no Stata required)
julia --project=. -t auto test/runtests.jl

# Native reghdfe & API polish tests (47 tests; no Stata required)
julia --project=. -t auto test/test_reghdfe.jl

# ETWFE-PPML tests (63 tests; no Stata required)
julia --project=. -t auto test/test_etwfe.jl

# lincom, wald_test & esttab format tests (89 tests; no Stata required)
julia --project=. -t auto test/test_esttab.jl

# Live Stata 19 parity validator (requires local Stata with ppmlhdfe & ppml_fe_bias)
julia --project=. -t auto test/validate_vs_stata.jl
```

---

## Author

**Pham Thai Binh, Ph.D**  
University of Economics Ho Chi Minh City (UEH)

---

## Acknowledgements & References

This package mirrors the algorithms and conventions of:
- Correia, S., Guimarães, P., & Zylkin, T. (2020). Fast Poisson estimation with high-dimensional fixed effects. *The Stata Journal*, 20(1), 95–115. (`ppmlhdfe`)
- Correia, S. (2016). A feasible estimator for linear models with multi-way fixed effects. (`reghdfe`)
- Weidner, M., & Zylkin, T. (2021). Bias and consistency in three-way gravity models. *Journal of International Economics*, 132, 103513. (`ppml_fe_bias`)
- Jann, B. (2007). Making regression tables simplified. *The Stata Journal*, 7(2), 227–244. (`esttab`)
- Nagengast, A. J., & Yotov, Y. V. (2025). Staggered difference-in-differences in gravity settings: Revisiting the effects of trade agreements. *American Economic Journal: Applied Economics*, 17(1), 271–296. (`etwfe_ppml`)
- Wooldridge, J. M. (2023). Simple approaches to nonlinear difference-in-differences with panel data. *The Econometrics Journal*, 26(3), 31–66. (ETWFE / QMLE)
- Rios-Avila, F. `jwdid`: Stata module for estimating Difference-in-Differences models using Extended Two-Way Fixed Effects.
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust inference with multiway clustering. *Journal of Business & Economic Statistics*, 29(2), 238–249.

---

## Citation

If you use `PPML.jl` in your research, please cite:

```bibtex
@software{pham_ppml_jl,
  author      = {Pham, Thai Binh},
  title       = {PPML.jl: Fast Stata-Compatible PPMLHDFE, RegHDFE, Bias Correction, and Table Export in Julia},
  institution = {University of Economics Ho Chi Minh City},
  year        = {2027},
  url         = {https://github.com/<your-username>/PPML.jl}
}
```

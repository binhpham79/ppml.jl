# Backward-compatible stub (reporting now lives in src/report.jl)
isdefined(Main, :PPML) || include(joinpath(@__DIR__, "src", "PPML.jl"))

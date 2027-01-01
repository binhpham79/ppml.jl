# Backward-compatible entrypoint forwarding to the full PPML module
include(joinpath(@__DIR__, "src", "PPML.jl"))
using .PPML

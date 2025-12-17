# Macro PS4 — Aiyagari VFI (Julia)

This repository contains Julia code for a macroeconomics problem set implementing Value Function Iteration (VFI) in a heterogeneous-agents (Aiyagari) setting. It computes optimal savings policies over asset and productivity grids, builds the stationary distribution, and plots asset supply `A(r)` against firm capital demand `K(r)`.

## Contents
- `PS4_init.jl`: Parameter setup, grids, Tauchen discretization, core VFI and aggregation.
- `PS4_solution.jl`: Alternative/cleaner implementation and plotting utilities.
- `JULIA.jl` / `finalsolution.jl`: Additional scripts used for running or packaging results (if present).

## Requirements
- Julia 1.9+ (tested on recent versions)
- Packages: `Distributions`, `LinearAlgebra`, `Plots`

## Quick Start
1. Open a Julia REPL and activate this folder:
   ```julia
   using Pkg
   Pkg.activate(".")
   Pkg.add(["Distributions", "Plots"])  # if not installed
   ```
2. Run the main script:
   ```julia
   include("PS4_init.jl")
   # or
   include("PS4_solution.jl")
   ```
3. The scripts will generate policy indices and plots comparing household asset supply and firm capital demand across interest rates.

## Notes
- Asset grids include a log-spaced option to increase resolution near low assets.
- Utility uses CRRA with parameter `mu`; infeasible consumption is penalized.
- Transition probabilities are from Tauchen’s method; ensure `(amax + shift) > 0` when using log-spaced grids.

## License
Add an MIT license if you plan to share or reuse the code.

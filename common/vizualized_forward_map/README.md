# Visualised forward maps

Plots of the Lorenz 63 / Lorenz 96 forward maps in `common/forward_maps/`. They only run the
simulator: **no optimisation / calibration / UQ algorithm is involved.**

```
julia --project=common/vizualized_forward_map -e 'using Pkg; Pkg.instantiate()'   # once

# from the repo root
julia --project=common/vizualized_forward_map common/vizualized_forward_map/plot_l63_forward_map.jl
julia --project=common/vizualized_forward_map common/vizualized_forward_map/plot_l63_prior_pushforward.jl
julia --project=common/vizualized_forward_map common/vizualized_forward_map/plot_l96_forward_map.jl [case ...]
julia --project=common/vizualized_forward_map common/vizualized_forward_map/plot_l96_prior_pushforward.jl [case ...]
# prior vs posterior, from per-cell CES posterior files that already hold the posterior pushforward
PRELIM_FILE=<l63_computed_preliminaries.jld2 of the run> julia --project=common/vizualized_forward_map common/vizualized_forward_map/plot_l63_posterior_pushforward.jl <posterior.jld2> [...]
PRELIM_FILE=<l96_computed_preliminaries_<case>.jld2 of the run> julia --project=common/vizualized_forward_map common/vizualized_forward_map/plot_l96_posterior_pushforward.jl <posterior.jld2> [...]
# initial ensemble members and the final value of an opt_experiments result (default: a KGMM-LM L96 spatial run of score_based_lm)
PRELIM_FILE=<l96_computed_preliminaries_<case>.jld2 of the run> julia --project=common/vizualized_forward_map common/vizualized_forward_map/plot_optimizer_pushforward.jl [<result.jld2> ...]
```

`case` is any of `const-force`, `vec-force`, `flux-force` (default: all three).
`N_PRIOR=200` sets the number of simulated prior samples in the prior-pushforward plots (default 100; 200 in the posterior plots).
The posterior plots also take `K_PLOT=last|all|1,5,10` (which k to draw, default the last) and write `output/posterior_pushforward_<posterior file name>_k<k>.png/.pdf`.
The forward runs made by the posterior plots (the simulated prior pushforward, shared by all seeds of a case) are cached in `output/cache/` under a hash of their inputs, so re-drawing a figure does not simulate again; `NO_CACHE=1` refreshes it, and `CACHE_VERSION` in `viz_posterior.jl` should be bumped when the forward map code changes.
`PRELIM_FILE` should be the preliminaries file of the run that produced the posterior: this directory's cached preliminaries are separate estimates (`R` and `ic_cov_sqrt` are re-estimated by sampling, and for L63 `y` differs too), so without it the data band can be slightly off.
PNGs are written to `output/`.

Style knobs live at the top of `viz_common.jl`: `FONT_SCALE` (fonts), `SIZE_SCALE` (canvas, so the large fonts fit),
`LW_SCALE` (line widths) and `dpi` (60: layout and font proportions do not depend on it, only the pixel count and so the file size;
the PNGs are roughly 0.5-1 MB each).

## Plots

| Script | Figure | What it shows |
|---|---|---|
| `plot_l63_forward_map.jl` | `l63_forward_map.png` | θ=(ρ,β) → the 9 window statistics G(θ) against the observation y ± σ → x–z phase portrait (bold = statistics window) |
| `plot_l96_forward_map.jl` | `l96_<case>_forward_map.png` | forcing F(i) → window mean/std per site G(θ) with ±σ → Hovmöller diagram per run with the window start marked |
| `plot_l63_prior_pushforward.jl` | `l63_prior_pushforward.png` | shaded prior densities of ρ, β; x–z trajectories of a few prior samples; histograms of the prior pushforward on each of the 9 statistics vs y ± σ |
| `plot_l96_prior_pushforward.jl` | `l96_<case>_prior_pushforward.png` | shaded prior density (const) or quantile bands (vec/flux) of the forcing; pushforward bands of window mean/std vs y ± σ |
| `plot_l63_posterior_pushforward.jl` | `posterior_pushforward_<file>_k<k>.png` | θ=(ρ,β) and the 9 statistics G(θ): prior (grey) and posterior (green) median with 15-85% error bars, truth / y in black |
| `plot_l96_posterior_pushforward.jl` | `posterior_pushforward_<file>_k<k>.png` | forcing F(i) and window mean / std G(θ): prior (grey) and posterior (green) median (thick line) with a 15-85% ribbon, truth / y in black |
| `plot_optimizer_pushforward.jl` | `optimizer_pushforward_<result file name>.png` | L96 forcing F(i) and window mean / std G(θ): one initial member (grey, `N_INIT=1`; taken from the cached prior pushforward as a stand-in), the optimizer's final value (orange) and the truth / y (black) |

The forward-map figures overlay three runs, in the same colours in every panel:

- **black**: truth parameter, spun-up initial condition `x0` (its statistics are exactly the observation `y`)
- **orange**: a different parameter (one seeded prior draw; for L63 the first draw with β < the true β, via `run_scenarios(...; alt_accept = ...)`), same `x0`
- **green**: truth parameter, a different initial condition (`x0 + ic_cov_sqrt*randn`, as used by the leaderboard methods)

In the L96 output panels, grey curves are statistics of more initial-condition-perturbed runs at the true parameter. Together with the
`±σ = sqrt(diag R)` band they show how much of G is chaos noise rather than signal (the L63 figure omits this cloud: `n_ic_cloud = 0`).

## Files

- `viz_common.jl`: model-agnostic helpers (palette, `VIZ_DEFAULTS` / `apply_viz_style!()`, window shading, quantile bands, `run_scenarios`, `prior_pushforward`)
- `viz_posterior.jl`: prior vs posterior panels in the style of the forward-map figures, from arrays only (no forward map is run, so any UQ
  method can use it). `posterior_ribbons_l96(...)` draws the forcing F(i) and G(θ) window mean / std; `posterior_ribbons_l63(...)` draws
  θ = (ρ, β) and the 9 statistics G(θ). Prior (grey) and posterior (green) are each their median (thick line / large marker) with a 15-85%
  ribbon / error bar, no individual samples; the truth and the data y are black, with no σ band. No trajectories and no initial-condition variants.
  It also reads a posterior file (`load_posterior_file`, only the needed keys), picks the k
  (`selected_ks`) and swaps in the run's own preliminaries (`with_preliminaries`). The style is applied per figure
  (`Plots.with(; VIZ_DEFAULTS...)`), so including this file does not change the global plot defaults of the including script.
- `viz_layout.jl`: the "Forcing | Dynamics | Observed statistics" frame (`framed_figure`: boxed columns, a Dynamics arrow with the model name per row, legend strip) shared by `combined_forward_map.jl` (Figure A) and the posterior / optimizer figures (one row each). Boxes and arrows are placed from the laid-out figure, so any number of rows works.
- `viz_optimizer.jl`: the figure builder `optimizer_pushforward_l96(...)` for initial ensemble members and the final optimizer value, from arrays only. `plot_optimizer_pushforward.jl` reads `final_params` and `final_output` from an opt_experiments result file; the initial members are samples of the prior (the same cached prior pushforward as the posterior plots, via `l96_prior_pushforward`), not the run's own saved ensemble, which result files do not contain.
- `l63_problem.jl`, `l96_problem.jl`: truth, prior, observation window of each problem. They mirror `uq_experiments/*/calibrate_l*.jl` and `l*_preliminaries.jl`
  (priors and `force_case_setup` are experiment-specific, so they are duplicated here rather than moved to `common/`).
  Spun-up `x0`, `R` and `ic_cov_sqrt` come from `compute_perfect_data` and are cached in `output/*.jld2` (git-ignored). The L96 `R` estimate takes a few minutes the first time.
- The two forward maps define clashing names (`LorenzConfig`, `stats`, ...), so L63 and L96 scripts run in separate Julia processes.

## Notes

- The shaded window is `stats_window_indices(config, obs)` converted to times. Column *j* holds time `(j-1)*dt`, so it reads e.g. `[29.99, 39.99]`
  rather than `[30, 40]`. This one-step offset is deliberate in the forward map (stored `y` files depend on it).
- A prior draw can land in a non-chaotic regime (e.g. L63 with small ρ relaxes to a fixed point); this is real behaviour of the forward map, not a bug.
  Change `seed` in `run_scenarios`, or pass an `alt_accept` predicate, to draw a different "different parameter".

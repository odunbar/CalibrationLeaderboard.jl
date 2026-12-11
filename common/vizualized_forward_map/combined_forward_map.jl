# Combined forward-map figures for the leaderboard experiments (L63, L96 const-force, L96 vec-force, L96 flux-force).
#
#   Figure A  (problem set-up)   one row per experiment, the same three columns in every row:
#                                  parameter θ  |  G(θ) first output group (window mean)  |  G(θ) second output group (window std; L63: (co)variance)
#                                the prior pushforward (5-95% only), the true forcing / observed data y, and the 5-95% ribbon of G
#                                over initial conditions at the true θ ("chaotic variability")
#   Figure B  (trajectories)     three panels in a row: the L96 constant-forcing Hovmöller diagram (p = 40), the L63 butterfly (x-z phase
#                                portrait) and the L96 sinusoidal-forcing (flux) Hovmöller diagram (p = 100). Truth parameter, spun-up
#                                initial condition; the statistics window is marked (dashed line / bold trajectory)
#
# Usage (from the repo root):
#   julia --project=common/vizualized_forward_map common/vizualized_forward_map/combined_forward_map.jl A [exp ...]
#   julia --project=common/vizualized_forward_map common/vizualized_forward_map/combined_forward_map.jl B
#
#   exp   is one of l63, const-force, vec-force, flux-force (default for A: all four). Figure B always draws const-force, l63, flux-force.
# Options (environment):
#   PRELIM_DIR   directory with l63_computed_preliminaries.jld2 / l96_computed_preliminaries_<case>.jld2 (x0, y, R, ic_cov_sqrt) of a run.
#                Default: this directory's cached ones (output/).
#   N_PRIOR=200  simulated prior samples;   N_CLOUD=30  IC-perturbed runs at the true parameter (Figure A ribbon)
#   TAG          appended to the figure file name
#   NO_CACHE=1   refresh the cache of forward runs (output/cache/, shared with the plot_*_pushforward.jl scripts)
#
# The L63 and L96 forward maps define clashing names and cannot be loaded in one Julia process. This script therefore runs itself in
# two worker processes (`worker l63 ...`, `worker l96 ...`) that write plain arrays to output/combined/bundle_<A|traj>_<exp>.jld2, and then
# draws the figure from those arrays in the parent process, which never loads a forward map.
#
# Writes output/combined_forward_map_A<TAG>.png/.pdf and output/combined_forward_map_B<TAG>.png/.pdf

const ROLE = (length(ARGS) >= 2 && ARGS[1] == "worker") ? ARGS[2] : "assemble"   # "l63" | "l96" | "assemble"

if ROLE == "l63"
    include(joinpath(@__DIR__, "l63_problem.jl"))
elseif ROLE == "l96"
    include(joinpath(@__DIR__, "l96_problem.jl"))
else
    include(joinpath(@__DIR__, "viz_common.jl"))
end
include(joinpath(@__DIR__, "viz_posterior.jl"))    # caches, prior-pushforward helper, save_posterior_figure
include(joinpath(@__DIR__, "viz_layout.jl"))       # Forcing | Dynamics | Observed statistics frame, fonts, GRID_DEFAULTS

const EXPERIMENTS = ["l63", "const-force", "vec-force", "flux-force"]
const EXP_LABEL = Dict("l63" => "L63", "const-force" => "L96", "vec-force" => "L96 spatial", "flux-force" => "L96 NN")
const A_ORDER = ["const-force", "l63", "vec-force", "flux-force"]               # Figure A, top to bottom
const B_EXPERIMENTS = ["const-force", "l63", "flux-force"]                       # Figure B, left to right
const B_HEADING = Dict("const-force" => "L96 (p=40, const.)", "l63" => "L63", "flux-force" => "L96 (p=100, sin.)")
const N_PRIOR = parse(Int, get(ENV, "N_PRIOR", "200"))
const N_CLOUD = parse(Int, get(ENV, "N_CLOUD", "30"))
const BUNDLE_DIR = joinpath(OUTPUT_DIR, "combined")
bundle_path(kind, exp) = joinpath(BUNDLE_DIR, "bundle_$(kind)_$(exp).jld2")

########################################################################
##################### Worker: arrays of one experiment ##################
########################################################################
# Figure A bundle (Dict of plain arrays):
#   model ("l63" | "l96"), exp, label, y, theta_truth (L63: (ρ,β); L96: forcing profile F(i)), output_names,
#   in_prior (L63: 2 x n θ; L96: n_F x n forcing), G_prior (n_out x n), G_cloud (n_out x n_cloud)
# Figure B bundle:
#   model, exp, label, states (n_state x n_time, truth run), dt, T, window_idx = [first, last] column of the statistics window

# The problem with the run's own preliminaries (x0, y, R, ic_cov_sqrt) if PRELIM_DIR is set.
function with_run_preliminaries(prob, file_name::AbstractString)
    dir = get(ENV, "PRELIM_DIR", "")
    isempty(dir) && return prob
    file = joinpath(dir, file_name)
    isfile(file) || error("PRELIM_DIR: no $(file_name) in $(dir)")
    return with_preliminaries(prob; file = file)
end

# Statistics of IC-perturbed runs at the true parameter: the chaos noise in G. Cached.
function ic_noise_cloud(prob, n::Integer)
    key = cache_key("ic_cloud", prob.name, n, 5, prob.x0, prob.ic_cov_sqrt, repr(prob.config), repr(prob.obs), prob.truth_θ)
    (G,) = cached("ic_cloud_$(prob.name)_n$(n)", key) do
        rng = MersenneTwister(5)
        G = reduce(hcat, run_forward(prob, prob.phi_truth, prob.x0 .+ prob.ic_cov_sqrt * randn(rng, prob.nx)).G for _ in 1:n)
        (G[:, finite_columns(G)],)
    end
    return G
end

# L63 prior pushforward: θ and G(θ) of the same draws (same computation and cache entry as plot_l63_posterior_pushforward.jl).
function l63_prior_pushforward(prob, prior, n_prior::Integer)
    forward(θ, rng) = run_forward(prob, prob.build(θ), prob.x0 .+ prob.ic_cov_sqrt * randn(rng, prob.nx)).G
    key = cache_key("l63", n_prior, 2, prob.x0, prob.ic_cov_sqrt, repr(prob.config), repr(prob.obs), prior_fingerprint(prior))
    cached("l63_prior_pushforward_n$(n_prior)", key) do
        rng = MersenneTwister(2)
        θ = sample_prior_constrained(rng, prior, n_prior)
        G = reduce(hcat, forward(θ[:, j], rng) for j in 1:n_prior)
        keep = finite_columns(G)
        length(keep) < n_prior && @warn "Dropped $(n_prior - length(keep)) prior samples with non-finite statistics"
        (θ[:, keep], G[:, keep])
    end
end

function l63_bundle()
    prob = with_run_preliminaries(l63_setup(), "l63_computed_preliminaries.jld2")
    θ_prior, G_prior = l63_prior_pushforward(prob, prob.prior, N_PRIOR)
    return Dict{String, Any}(
        "model" => "l63", "exp" => "l63", "label" => EXP_LABEL["l63"],
        "y" => prob.y, "theta_truth" => Float64.(prob.truth_θ), "output_names" => prob.output_names,
        "in_prior" => θ_prior, "G_prior" => G_prior, "G_cloud" => ic_noise_cloud(prob, N_CLOUD),
    )
end

function l96_bundle(case::AbstractString)
    prob = with_run_preliminaries(l96_setup(case), "l96_computed_preliminaries_$(case).jld2")
    F_prior, G_prior = l96_prior_pushforward(prob, case, prob.prior, N_PRIOR)
    return Dict{String, Any}(
        "model" => "l96", "exp" => case, "label" => EXP_LABEL[case],
        "y" => prob.y, "theta_truth" => Float64.(forcing_profile(prob.phi_truth, prob.x0)), "output_names" => prob.output_names,
        "in_prior" => F_prior, "G_prior" => G_prior, "G_cloud" => ic_noise_cloud(prob, N_CLOUD),
    )
end

# Truth run (true parameter, spun-up initial condition) for the trajectory figure.
function trajectory_bundle(model::AbstractString, exp::AbstractString)
    prob = model == "l63" ? with_run_preliminaries(l63_setup(), "l63_computed_preliminaries.jld2") :
           with_run_preliminaries(l96_setup(exp), "l96_computed_preliminaries_$(exp).jld2")
    r = run_forward(prob, prob.phi_truth, prob.x0)
    idx = stats_window_indices(prob.config, prob.obs)
    return Dict{String, Any}(
        "model" => model, "exp" => exp, "label" => EXP_LABEL[exp],
        "states" => Matrix{Float64}(r.states), "dt" => prob.dt, "T" => prob.T, "window_idx" => [first(idx), last(idx)],
    )
end

# `julia combined_forward_map.jl worker <l63|l96> <A|traj> exp ...`: writes output/combined/bundle_<A|traj>_<exp>.jld2
function worker_main(args)
    model, kind, exps = args[2], args[3], args[4:end]
    mkpath(BUNDLE_DIR)
    for exp in exps
        @info "Combined forward map ($(kind)): $(exp)"
        b = kind == "traj" ? trajectory_bundle(model, exp) : (model == "l63" ? l63_bundle() : l96_bundle(exp))
        JLD2.save(bundle_path(kind, exp), b)
    end
end

########################################################################
##################### Figure A: the grid #################################
########################################################################

# 5-95% interval bar at x for the samples v (no median marker).
stat_interval!(p, x, v; color) = plot!(p, [x, x], quantile(v, [0.05, 0.95]); color = color, linewidth = lw(5), alpha = 0.7, label = false)

# Shaded 5-95% interval across the columns of M (no median line).
function interval_ribbon!(p, x, M::AbstractMatrix; color, alpha = 0.3, qlo = 0.05, qhi = 0.95)
    lo, hi = row_quantile(M, qlo), row_quantile(M, qhi)
    plot!(p, x, (lo .+ hi) ./ 2; ribbon = ((hi .- lo) ./ 2, (hi .- lo) ./ 2), fillalpha = alpha, color = color, linewidth = 0, label = false)
end

# --- L96 row: forcing F(i) | window mean per site | window std per site ---
function l96_row(b)
    F_prior, G_prior, y = b["in_prior"], b["G_prior"], b["y"]
    nx = length(y) ÷ 2
    sites_F, sites = 1:size(F_prior, 1), 1:nx

    p_in = plot(; xlabel = "site i", ylabel = b["label"], legend = false)
    interval_ribbon!(p_in, sites_F, F_prior; color = PRIOR_COLOR)
    plot!(p_in, sites_F, b["theta_truth"]; color = INK_COLOR, linewidth = lw(2.5), label = false)

    function output_panel(rows, name)
        p = plot(; xlabel = "site i", ylabel = name, legend = false)
        interval_ribbon!(p, sites, G_prior[rows, :]; color = PRIOR_COLOR)
        interval_ribbon!(p, sites, b["G_cloud"][rows, :]; color = MUTED_COLOR, alpha = 0.5)   # chaotic variability at the true θ
        plot!(p, sites, y[rows]; color = INK_COLOR, linewidth = lw(2.5), label = false)
        p
    end
    return [p_in, output_panel(1:nx, "window mean"), output_panel((nx + 1):(2 * nx), "window std")]
end

# --- L63 row: (ρ, β) plane | the three means | the six second moments ---
function l63_row(b)
    θ_prior, G_prior, y, θ_truth = b["in_prior"], b["G_prior"], b["y"], b["theta_truth"]

    # axes spanning the bulk (1-99%) of the prior and the truth
    function span(k)
        lo, hi = extrema(vcat(quantile(θ_prior[k, :], [0.01, 0.99]), θ_truth[k]))
        pad = 0.05 * (hi - lo)
        return (lo - pad, hi + pad)
    end
    p_in = plot(; xlabel = "ρ", ylabel = "$(b["label"])\nβ", legend = false, xlims = span(1), ylims = span(2))
    # the prior as the box of its marginal 5-95% intervals
    (x0, x1), (y0, y1) = quantile(θ_prior[1, :], [0.05, 0.95]), quantile(θ_prior[2, :], [0.05, 0.95])
    plot!(p_in, Shape([x0, x1, x1, x0], [y0, y0, y1, y1]); fillcolor = PRIOR_COLOR, fillalpha = 0.3, linecolor = PRIOR_COLOR, linewidth = lw(1.5), label = false)
    scatter!(p_in, [θ_truth[1]], [θ_truth[2]]; marker = :star5, markersize = MS_BUMP * 18, color = INK_COLOR, label = false)

    stat_panels = map(L63_GROUPS) do (idx, names, ttl)
        p = plot(; xticks = (1:length(idx), names), xlims = (0.4, length(idx) + 0.6), xlabel = "statistic", ylabel = ttl, legend = false)
        for (j, k) in enumerate(idx)
            stat_interval!(p, j - 0.2, G_prior[k, :]; color = PRIOR_COLOR)
            stat_interval!(p, j + 0.2, b["G_cloud"][k, :]; color = MUTED_COLOR)   # chaotic variability at the true θ
            scatter!(p, [j + 0.2], [y[k]]; color = INK_COLOR, markersize = MS_BUMP * 11, label = false)
        end
        ymargins!(p)
        p
    end
    return [p_in, stat_panels...]
end

const A_LEGEND_ENTRIES = [
    ("prior (5–95%)", PRIOR_COLOR, 4.0, 0.5),
    ("chaotic variability (5–95%)", MUTED_COLOR, 4.0, 0.7),
    ("true forcing and observed data", INK_COLOR, 2.5, 1.0),
]

function figure_A(bundles)
    Plots.with(; GRID_DEFAULTS...) do
        rows = [b["model"] == "l63" ? l63_row(b) : l96_row(b) for b in bundles]
        col1 = [r[1] for r in rows]                          # parameters / forcing
        col23 = reduce(vcat, [[r[2], r[3]] for r in rows])   # the two statistics columns, row by row
        framed_figure(col1, col23, [uppercase(b["model"]) for b in bundles]; legend_entries = A_LEGEND_ENTRIES)
    end
end

########################################################################
##################### Figure B: trajectories #############################
########################################################################

const B_FONT_MULT = 2                      # Figure B fonts, relative to GRID_DEFAULTS (Figure A)
const SPINUP_GREY = "#6b6b6b"              # spin-up part of the L63 trajectory (before the statistics window)
const STATS_RED = "#d62a2a"                # statistics-window part of the L63 trajectory
const B_DEFAULTS = merge(GRID_DEFAULTS, (;
    tickfontsize = B_FONT_MULT * GRID_DEFAULTS.tickfontsize, guidefontsize = B_FONT_MULT * GRID_DEFAULTS.guidefontsize,
    titlefontsize = B_FONT_MULT * GRID_DEFAULTS.titlefontsize, legendfontsize = B_FONT_MULT * GRID_DEFAULTS.legendfontsize,
))

# L96 Hovmöller diagram (site i against time) of the truth run: the spin-up before the statistics window is overlaid in grey and
# the start of the window is marked.
function hovmoller_panel(b)
    st, dt, T = b["states"], b["dt"], b["T"]
    nx = size(st, 1)
    t = time_axis(st, dt)
    t0, _ = window_times(b["window_idx"][1]:b["window_idx"][2], dt)
    clim = maximum(abs, st)
    p = heatmap(t, 1:nx, st; color = :balance, clims = (-clim, clim), colorbar = false, xlabel = "time", ylabel = "site i",
        title = B_HEADING[b["exp"]], xticks = 0:(T > 20 ? 20 : 5):T)
    vspan!(p, [0, t0]; color = MUTED_COLOR, alpha = 0.55, linewidth = 0, label = false)   # spin-up
    vline!(p, [t0]; color = :black, linestyle = :dash, linewidth = lw(2), label = false)
    p
end

# L63 butterfly: x-z phase portrait of the truth run, dark grey for the spin-up before the statistics window and bold red inside it.
function butterfly_panel(b)
    idx = b["window_idx"][1]:b["window_idx"][2]
    p = plot(; xlabel = "x", ylabel = "z", title = B_HEADING[b["exp"]], legend = false, xticks = [-10, 0, 10])
    st = b["states"]
    pre = 1:first(idx)
    plot!(p, st[1, pre], st[3, pre]; color = SPINUP_GREY, linewidth = lw(1.0), label = false)
    plot!(p, st[1, idx], st[3, idx]; color = STATS_RED, linewidth = lw(2.2), label = false)
    p
end

function figure_B(bundles)
    Plots.with(; B_DEFAULTS...) do
        panels = [b["model"] == "l63" ? butterfly_panel(b) : hovmoller_panel(b) for b in bundles]
        plot(panels...; layout = (1, length(panels)), size = figsize(3600, 1060), left_margin = 90Plots.mm, right_margin = 20Plots.mm,
            top_margin = 44Plots.mm, bottom_margin = 80Plots.mm)
    end
end

########################################################################
############################ Driver ######################################
########################################################################

# Run this script as a worker (separate process, one forward map) for the experiments `exps` of one model.
function run_worker(model::AbstractString, kind::AbstractString, exps)
    isempty(exps) && return
    foreach(e -> rm(bundle_path(kind, e); force = true), exps)   # never draw a stale bundle if a worker fails
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) $(@__FILE__) worker $model $kind $exps`
    @info "Starting worker" model kind experiments = exps
    run(cmd)
end

function assemble_main(args)
    usage = "usage: combined_forward_map.jl A [exp ...]   |   combined_forward_map.jl B   (see the header of this file)"
    isempty(args) && error(usage)
    fig_kind = uppercase(args[1])
    fig_kind in ("A", "B") || error(usage)
    kind = fig_kind == "A" ? "A" : "traj"
    exps = fig_kind == "A" ? String.(length(args) > 1 ? args[2:end] : EXPERIMENTS) : B_EXPERIMENTS
    all(in(EXPERIMENTS), exps) || error("unknown experiment in $(exps); expected $(EXPERIMENTS)")
    allunique(exps) || error("an experiment is given twice: $(exps)")
    fig_kind == "A" && sort!(exps; by = e -> findfirst(==(e), A_ORDER))

    mkpath(BUNDLE_DIR)
    run_worker("l63", kind, filter(==("l63"), exps))
    run_worker("l96", kind, filter(!=("l63"), exps))

    bundles = [JLD2.load(bundle_path(kind, e)) for e in exps]
    fig = fig_kind == "A" ? figure_A(bundles) : figure_B(bundles)
    @info "Saved figure" save_posterior_figure(fig, OUTPUT_DIR, "combined_forward_map_$(fig_kind)" * get(ENV, "TAG", ""))
end

if abspath(PROGRAM_FILE) == @__FILE__
    ROLE == "assemble" ? assemble_main(ARGS) : worker_main(ARGS)
end

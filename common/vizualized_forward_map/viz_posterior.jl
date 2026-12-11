# Prior vs posterior panels in the style of the forward-map figures (plot_l63_forward_map.jl / plot_l96_forward_map.jl).
#
# Model-agnostic: the functions take arrays only (no forward map, no algorithm is run), so any UQ method can hand over
# its prior and posterior samples. Used by plot_l63_posterior_pushforward.jl / plot_l96_posterior_pushforward.jl in this directory.
#
# Shared conventions
#   * Prior and posterior are each drawn as their median (thick line / marker) with the 15-85% interval (ribbon / error bar).
#     No individual samples. The truth / data y is plain black, without a σ band.
#   * Colours: black = truth, grey = prior, green = posterior.
#   * No trajectories and no initial-condition variants are drawn.
#
# Environment: Plots, StatsPlots, Statistics, LinearAlgebra, EnsembleKalmanProcesses (the packages viz_common.jl loads).
# Including this file does not change the global plot defaults: each figure is built inside `Plots.with(; VIZ_DEFAULTS...)`.

@isdefined(VIZ_DEFAULTS) || include(joinpath(@__DIR__, "viz_common.jl"))
include(joinpath(@__DIR__, "viz_layout.jl"))   # Forcing | Dynamics | Observed statistics frame (framed_figure), fonts, lw
using JLD2
include(joinpath(@__DIR__, "..", "uq_metrics", "coverage_metrics.jl"))   # R-whitened PCA basis, as used by the coverage metric

const PRIOR_GREY = MUTED_COLOR      # prior (grey) in the posterior figures
const POSTERIOR_COLOR = "#1baf7a"   # posterior (the green of "different x₀" in the forward-map figures, which is not drawn here)
const MEAN_LW = 3.5                 # median line, thicker than the sample lines
const WHITENED_COLOR = "#0b5d41"    # dark green: the R-whitened (coverage-metric) interval of the posterior
const R_VARIANCE_RETAIN = 0.99      # fraction of R variance retained by the whitened PCA; same as R_variance_retain in exp_to_leaderboard.jl

########################################################################
############################ Building blocks ############################
########################################################################

# 15-85% ribbon around the median of the columns of M (draw it first; the median line itself is `median_line!`).
function band_fill!(p, x, M::AbstractMatrix; color)
    m = row_quantile(M, 0.5)
    q15, q85 = row_quantile(M, 0.15), row_quantile(M, 0.85)
    plot!(p, x, m; ribbon = (m .- q15, q85 .- m), fillalpha = 0.25, color = color, linewidth = 0, label = false)
end

"""
    whitened_ribbon(G, R; retain_var = R_VARIANCE_RETAIN, qlo = 0.15, qhi = 0.85)

Ribbon `(down, up)` around the raw per-output median of `G` (n_out x n_samples), built from the quantiles the coverage metric uses.
The samples are whitened exactly as in exp_to_leaderboard.jl (R = VΛVᵀ, x̃ = Λ^(-1/2) Vᵀ x, truncated to `retain_var`), and in each whitened
component d the marginal offsets δlo_d = median - q_qlo and δhi_d = q_qhi - median are taken (the diagonal components, as marginal_coverage
uses them). They are mapped back with A = V Λ^(1/2) as the diagonal of the mapped covariance:
`down[i] = sqrt(Σ_d A_id² δlo_d²)`, `up[i] = sqrt(Σ_d A_id² δhi_d²)`. For a diagonal R this reduces to the raw row-quantile ribbon of
`band_fill!`; otherwise it carries the coupling of the outputs through R. It is a pointwise summary, not the exact image of the whitened
quantile region (that has no per-output ribbon: the corner curves A·q cross because A has mixed signs).
Returns `((down, up), basis)`.
"""
function whitened_ribbon(G::AbstractMatrix, R::AbstractMatrix; retain_var::Real = R_VARIANCE_RETAIN, qlo = 0.15, qhi = 0.85)
    basis = whitened_pca_basis(R, retain_var)
    W = whiten_samples(basis, Matrix(G'))                        # n_samples x k_R
    med = [quantile(c, 0.5) for c in eachcol(W)]
    δhi = [quantile(c, qhi) for c in eachcol(W)] .- med          # ≥ 0
    δlo = med .- [quantile(c, qlo) for c in eachcol(W)]          # ≥ 0
    A2 = (basis.V .* sqrt.(basis.λ)') .^ 2                       # n_out x k_R, squared whitened -> raw map
    return (sqrt.(A2 * δlo .^ 2), sqrt.(A2 * δhi .^ 2)), basis
end

# Fraction of whitened components whose truth lies at or below the qlo / qhi quantile of the samples, as marginal_coverage counts it.
function log_whitened_coverage(G::AbstractMatrix, y::AbstractVector, basis; qs = (0.15, 0.85), label = "")
    cov = marginal_coverage(whiten_samples(basis, Matrix(G')), whiten_vector(basis, y), collect(qs))
    @info "R-whitened coverage of the truth ($(label), $(basis.k_R) modes): " * join(("q$(q) → $(round(c; digits = 3))" for (q, c) in zip(qs, cov)), ", ")
    return cov
end

# Median of the columns of M as a thick line.
median_line!(p, x, M::AbstractMatrix; color, label) =
    plot!(p, x, row_quantile(M, 0.5); color = color, linewidth = lw(MEAN_LW), label = label)

# Vertical error bar (thick bar + caps) from lo to hi at x.
function vbar!(p, x, lo, hi; color, cap = 0.1, width = 2.5)
    plot!(p, [x, x], [lo, hi]; color = color, linewidth = lw(width), label = false)
    for e in (lo, hi)
        plot!(p, [x - cap, x + cap], [e, e]; color = color, linewidth = lw(width), label = false)
    end
end

# Horizontal error bar from lo to hi at height y.
function hbar!(p, y, lo, hi; color, cap = 0.0, width = 2.5)
    plot!(p, [lo, hi], [y, y]; color = color, linewidth = lw(width), label = false)
    for e in (lo, hi)
        plot!(p, [e, e], [y - cap, y + cap]; color = color, linewidth = lw(width), label = false)
    end
end

# Save a figure as PNG and PDF (name without extension) in `dir`.
function save_posterior_figure(fig, dir::AbstractString, name::AbstractString)
    mkpath(dir)
    Plots.with(; VIZ_DEFAULTS...) do
        savefig(fig, joinpath(dir, name * ".png"))
        savefig(fig, joinpath(dir, name * ".pdf"))
    end
    return joinpath(dir, name * ".png")
end

########################################################################
################### Reading a posterior file ############################
########################################################################

# Reads only the keys the posterior-pushforward figures need from a CES-style per-cell posterior file (the file also holds
# emulator training data and encoders, which are not loaded). The pushforward keys are added to that file by
# uq_experiments/calibrate_emulate_sample/pushforward_from_posterior_l{63,96}.jl.
function load_posterior_file(path::AbstractString)
    jldopen(path, "r") do f
        have = keys(f)
        for k in ("posteriors_by_k", "priors", "k_values", "pushforward_output_samples", "pushforward_k_values")
            k in have || error("$(path) has no key \"$(k)\" (run pushforward_from_posterior_l*.jl on it first)")
        end
        (
            posteriors_by_k = f["posteriors_by_k"],                 # k => ParameterDistribution of posterior samples
            priors = try   # a stored Parameterized MvNormal may not reload under other Distributions / PDMats versions
                f["priors"]
            catch err
                @warn "could not read the prior from $(basename(path)) ($(typeof(err))); using the prior of the problem definition instead"
                nothing
            end,
            k_values = f["k_values"],
            pf_output = f["pushforward_output_samples"],            # (n_samples, n_output, n_k)
            pf_k_values = f["pushforward_k_values"],
            pf_forcing = "pushforward_forcing_samples" in have ? f["pushforward_forcing_samples"] : nothing,   # L96 only
            truth_forcing = "truth_forcing" in have ? f["truth_forcing"] : nothing,                              # L96 only
        )
    end
end

# Which k to draw: K_PLOT=last (default), all, or a comma list such as 1,5,10.
function selected_ks(k_values, spec::AbstractString = get(ENV, "K_PLOT", "last"))
    spec == "all" && return collect(k_values)
    spec == "last" && return [maximum(k_values)]
    return [k for k in parse.(Int, split(spec, ",")) if k in k_values]
end

# The observation data (x0, y, R, ic_cov_sqrt) the posterior was calibrated with. The cached preliminaries of
# this directory's output/ are separate estimates (R and ic_cov_sqrt are re-estimated by sampling), so point PRELIM_FILE at
# the l*_computed_preliminaries*.jld2 of the run that produced the posterior.
function with_preliminaries(prob; file::AbstractString = get(ENV, "PRELIM_FILE", ""))
    if isempty(file)
        @warn "PRELIM_FILE not set: using this directory's cached preliminaries, whose y / R may differ from those the posterior was calibrated with"
        return prob
    end
    pre = load_preliminaries(file)   # from the forward map that is included
    return merge(prob, (x0 = pre.x0, y = pre.y, R = pre.R, ic_cov_sqrt = pre.ic_cov_sqrt))
end

# Keep the columns whose output is finite everywhere (a chaotic blow-up would break the quantiles).
finite_columns(G::AbstractMatrix) = [j for j in 1:size(G, 2) if all(isfinite, view(G, :, j))]

figure_tag(path::AbstractString) = replace(basename(path), ".jld2" => "")

########################################################################
##################### Cache of the forward runs ##########################
########################################################################
# The figures only depend on the posterior file plus the forward-map runs made here (the simulated prior pushforward). These runs
# are cached in output/cache/, so re-drawing a figure (new style, other k, other seed of the same case) does not simulate again. An entry is named by a hash of everything that determines it (case, N_PRIOR, seed, x0,
# ic_cov_sqrt, run config, prior), so changed inputs make a new entry. Bump CACHE_VERSION when the forward map code changes;
# NO_CACHE=1 ignores and refreshes the cache.

const CACHE_VERSION = 1
const CACHE_DIR = joinpath(OUTPUT_DIR, "cache")
cache_key(parts...) = string(hash((CACHE_VERSION, parts...)), base = 16)

# Fingerprint of a prior (mean and covariance in the unconstrained space).
prior_fingerprint(prior) = (Float64.(vcat(mean(prior))), Float64.(vcat(cov(prior))))   # vcat: a scalar prior gives a number

# `compute()` returns a tuple of arrays; it is run only if there is no cache entry `name`_`key`.
function cached(compute::Function, name::AbstractString, key::AbstractString)
    path = joinpath(CACHE_DIR, "$(name)_$(key).jld2")
    if isfile(path) && get(ENV, "NO_CACHE", "0") != "1"
        try
            value = JLD2.load(path, "value")
            @info "Using cached forward runs" path
            return value
        catch err
            @warn "unreadable cache entry $(path) ($(typeof(err))); recomputing"
        end
    end
    value = compute()
    mkpath(CACHE_DIR)
    tmp = splitext(path)[1] * ".tmp.$(getpid()).jld2"   # JLD2 picks the format from the extension
    JLD2.save(tmp, "value", value)
    mv(tmp, path; force = true)
    @info "Cached forward runs" path
    return value
end

# Plot-title label of each L96 forcing case.
const L96_TITLE_LABEL = Dict("const-force" => "L96", "vec-force" => "L96 spatial", "flux-force" => "L96 NN")

# Simulated prior pushforward of an L96 problem: forcing and G(θ) of the same `n_prior` draws (column j = draw j), non-finite
# runs dropped. Cached (see above); shared by the posterior and optimizer plots, which use the same prior and so the same entry.
function l96_prior_pushforward(prob, case::AbstractString, prior, n_prior::Integer)
    key = cache_key(case, n_prior, 2, prob.x0, prob.ic_cov_sqrt, repr(prob.config), repr(prob.obs), prob.truth_θ, prior_fingerprint(prior))
    cached("l96_prior_pushforward_$(case)_n$(n_prior)", key) do
        rng = MersenneTwister(2)
        θ = sample_prior_constrained(rng, prior, n_prior)
        F = reduce(hcat, forcing_profile(prob.build(θ[:, j]), prob.x0) for j in 1:n_prior)
        G = reduce(hcat, run_forward(prob, prob.build(θ[:, j]), prob.x0 .+ prob.ic_cov_sqrt * randn(rng, prob.nx)).G for j in 1:n_prior)
        keep = finite_columns(G)
        length(keep) < n_prior && @warn "Dropped $(n_prior - length(keep)) prior samples with non-finite statistics"
        (F[:, keep], G[:, keep])
    end
end

########################################################################
############################ Lorenz 96 ##################################
########################################################################

# Legend strip entries of the posterior figures.
posterior_legend_entries(truth_label) = [
    ("prior: median, 15–85%", PRIOR_GREY, 4.0, 0.7),
    ("posterior: median, 15–85%", POSTERIOR_COLOR, 4.0, 0.9),
    (truth_label, INK_COLOR, 2.5, 1.0),
]

"""
    posterior_ribbons_l96(; F_truth, F_prior, F_post, y, G_prior, G_post, label = "L96", R = nothing)

Forcing F(i) -> G(θ) (window mean and window std per site), as in plot_l96_forward_map.jl, in the frame of `framed_figure`
(Forcing | Dynamics | Observed statistics). The prior (grey) and posterior (green) are drawn as their median (thick line) with a 15-85%
ribbon; the truth F and the data y are black. If the observation covariance `R` is given, the R-whitened coverage of the truth by the
posterior pushforward is logged (see `log_whitened_coverage`). `label` names the forcing case (y label of the first panel).
`F_*` are (n_forcing x n_samples), `G_*` are (2nx x n_samples), `y` has length 2nx (mean block, then std block). Returns the figure.
"""
function posterior_ribbons_l96(;
    F_truth::AbstractVector, F_prior::AbstractMatrix, F_post::AbstractMatrix,
    y::AbstractVector, G_prior::AbstractMatrix, G_post::AbstractMatrix,
    label::AbstractString = "L96",
    R::Union{Nothing, AbstractMatrix} = nothing,
)
    nx = length(y) ÷ 2
    sites_F, sites = 1:length(F_truth), 1:nx
    # R-whitened coverage of the truth (the metric's quantity), logged: it has no faithful per-site picture in the output space
    isnothing(R) || log_whitened_coverage(G_post, y, whitened_pca_basis(R, R_VARIANCE_RETAIN); label = "L96 posterior")
    Plots.with(; GRID_DEFAULTS...) do
        # --- input: forcing profiles ---
        p_force = plot(; xlabel = "site i", ylabel = label, legend = false)
        band_fill!(p_force, sites_F, F_prior; color = PRIOR_GREY)
        band_fill!(p_force, sites_F, F_post; color = POSTERIOR_COLOR)
        median_line!(p_force, sites_F, F_prior; color = PRIOR_GREY, label = false)
        median_line!(p_force, sites_F, F_post; color = POSTERIOR_COLOR, label = false)
        plot!(p_force, sites_F, F_truth; color = INK_COLOR, linewidth = lw(2.5), label = false)

        # --- output: window mean and std per site ---
        function output_panel(rows, name)
            p = plot(; xlabel = "site i", ylabel = name, legend = false)
            band_fill!(p, sites, G_prior[rows, :]; color = PRIOR_GREY)
            band_fill!(p, sites, G_post[rows, :]; color = POSTERIOR_COLOR)
            median_line!(p, sites, G_prior[rows, :]; color = PRIOR_GREY, label = false)
            median_line!(p, sites, G_post[rows, :]; color = POSTERIOR_COLOR, label = false)
            plot!(p, sites, y[rows]; color = INK_COLOR, linewidth = lw(2.5), label = false)
            p
        end
        framed_figure([p_force], [output_panel(1:nx, "window mean"), output_panel((nx + 1):(2 * nx), "window std")], ["L96"];
            legend_entries = posterior_legend_entries("true forcing and observed data"))
    end
end

########################################################################
############################ Lorenz 63 ##################################
########################################################################

"""
    posterior_ribbons_l63(; θ_truth, θ_prior, θ_post, y, G_prior, G_post, param_names, output_names, R = nothing)

θ = (ρ, β) -> G(θ) (the 9 window statistics: the three means, then the six second moments), as in plot_l63_forward_map.jl, in the
frame of `framed_figure` (Forcing | Dynamics | Observed statistics). The prior (grey) and posterior (green) are drawn as their median
(large marker) with a 15-85% error bar; the truth θ† and the data y are black. If the observation covariance `R` is given, each
posterior statistic also gets a second, dark-green bar to the right: the 15-85% interval taken per R-whitened PCA component (the
quantity the coverage metric tests), mapped back to the output space (see `whitened_ribbon`).
`θ_*` are (2 x n_samples), `G_*` are (9 x n_samples). Returns the figure.
"""
function posterior_ribbons_l63(;
    θ_truth::AbstractVector, θ_prior::AbstractMatrix, θ_post::AbstractMatrix,
    y::AbstractVector, G_prior::AbstractMatrix, G_post::AbstractMatrix,
    param_names = ["ρ", "β"], output_names = string.(1:length(y)),
    R::Union{Nothing, AbstractMatrix} = nothing,
)
    whitened = nothing
    if !isnothing(R)
        whitened, basis = whitened_ribbon(G_post, R)
        log_whitened_coverage(G_post, y, basis; label = "L63 posterior")
    end
    Plots.with(; GRID_DEFAULTS...) do
        # --- input: (ρ, β) plane, axes spanning the bulk (1-99%) of the prior, the posterior and the truth ---
        function span(k)
            lo, hi = extrema(vcat(quantile(θ_prior[k, :], [0.01, 0.99]), quantile(θ_post[k, :], [0.01, 0.99]), θ_truth[k]))
            pad = 0.05 * (hi - lo)
            return (lo - pad, hi + pad)
        end
        xs, ys = span(1), span(2)
        p_theta = plot(; xlabel = param_names[1], ylabel = "L63\n$(param_names[2])", legend = false, xlims = xs, ylims = ys)
        cap_x, cap_y = 0.012 * (xs[2] - xs[1]), 0.012 * (ys[2] - ys[1])
        for (θ, c) in ((θ_prior, PRIOR_GREY), (θ_post, POSTERIOR_COLOR))
            m = [quantile(θ[k, :], 0.5) for k in 1:2]
            q15 = [quantile(θ[k, :], 0.15) for k in 1:2]
            q85 = [quantile(θ[k, :], 0.85) for k in 1:2]
            hbar!(p_theta, m[2], q15[1], q85[1]; color = c, cap = cap_y)
            vbar!(p_theta, m[1], q15[2], q85[2]; color = c, cap = cap_x)
            scatter!(p_theta, [m[1]], [m[2]]; color = c, marker = :circle, markersize = MS_BUMP * 14, label = false)
        end
        scatter!(p_theta, [θ_truth[1]], [θ_truth[2]]; marker = :star5, markersize = MS_BUMP * 18, color = INK_COLOR, label = false)

        # --- output: the window statistics G(θ), the means and the second moments in one panel each: prior | posterior | data ---
        off = 0.27
        stat_panels = map(L63_GROUPS) do (idx, names, ttl)
            p = plot(; xticks = (1:length(idx), names), xlims = (0.4, length(idx) + 0.6), xlabel = "statistic", ylabel = ttl, legend = false)
            for (G, c, o) in ((G_prior, PRIOR_GREY, -off), (G_post, POSTERIOR_COLOR, +off))
                m = row_quantile(G, 0.5)
                q15, q85 = row_quantile(G, 0.15), row_quantile(G, 0.85)
                for (j, k) in enumerate(idx)
                    vbar!(p, j + o, q15[k], q85[k]; color = c, cap = 0.09)
                end
                scatter!(p, (1:length(idx)) .+ o, m[idx]; color = c, marker = :circle, markersize = MS_BUMP * 12, label = false)
            end
            if !isnothing(whitened)
                (down, up) = whitened
                m = row_quantile(G_post, 0.5)
                for (j, k) in enumerate(idx)
                    vbar!(p, j + off + 0.2, m[k] - down[k], m[k] + up[k]; color = WHITENED_COLOR, cap = 0.09)
                end
                scatter!(p, (1:length(idx)) .+ (off + 0.2), m[idx]; color = WHITENED_COLOR, marker = :diamond, markersize = MS_BUMP * 9, label = false)
            end
            scatter!(p, 1:length(idx), y[idx]; color = INK_COLOR, markersize = MS_BUMP * 11, label = false)
            ymargins!(p)
            p
        end
        entries = posterior_legend_entries("true parameter and observed data")
        isnothing(whitened) || push!(entries, ("posterior: R-whitened 15–85%", WHITENED_COLOR, 4.0, 1.0))
        framed_figure([p_theta], stat_panels, ["L63"]; legend_entries = entries)
    end
end

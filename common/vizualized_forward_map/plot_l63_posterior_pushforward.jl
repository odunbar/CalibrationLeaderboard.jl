# Lorenz 63 prior vs posterior, pushed through the forward map (no fitting algorithm is run).
#
#   PRELIM_FILE=<l63_computed_preliminaries.jld2 of the run> \
#   julia --project=common/vizualized_forward_map common/vizualized_forward_map/plot_l63_posterior_pushforward.jl <posterior.jld2> [...]
#
# <posterior.jld2> is a per-cell CES posterior file that already holds the posterior pushforward (written by
# uq_experiments/calibrate_emulate_sample/pushforward_from_posterior_l63.jl). Only the needed keys are read from it. Options:
#   PRELIM_FILE  x0, y, R, ic_cov_sqrt of the run that produced the posterior (default: this directory's cache, which may differ)
#   N_PRIOR=200  number of simulated prior samples
#   K_PLOT=last  which k to draw: last (default), all, or a list like 1,5,10
#   NO_CACHE=1   ignore and refresh the cache of forward runs (output/cache/, see viz_posterior.jl)
# Shows θ = (ρ, β) -> G(θ) (the 9 window statistics), as in plot_l63_forward_map.jl. The prior (grey) and posterior (green) are drawn as
# their median (large marker) with a 15-85% error bar (no individual samples), plus the R-whitened 15-85% interval of the coverage metric (dark green); the truth / y is black (no σ band).
# No trajectories, no initial-condition variants.
#
# Writes output/posterior_pushforward_<file name>_k<k>.png/.pdf

include(joinpath(@__DIR__, "l63_problem.jl"))
include(joinpath(@__DIR__, "viz_posterior.jl"))

function plot_file(path::AbstractString)
    @info "Lorenz 63 posterior pushforward: $(basename(path))"
    n_prior = parse(Int, get(ENV, "N_PRIOR", "200"))

    prob = with_preliminaries(l63_setup())
    post = load_posterior_file(path)
    forward(θ, rng) = run_forward(prob, prob.build(θ), prob.x0 .+ prob.ic_cov_sqrt * randn(rng, prob.nx)).G

    # --- prior pushforward: θ and G(θ) of the same draws (column j = draw j); cached, see viz_posterior.jl ---
    prior = something(post.priors, prob.prior)
    key = cache_key("l63", n_prior, 2, prob.x0, prob.ic_cov_sqrt, repr(prob.config), repr(prob.obs), prior_fingerprint(prior))
    θ_prior, G_prior = cached("l63_prior_pushforward_n$(n_prior)", key) do
        rng = MersenneTwister(2)
        θ = sample_prior_constrained(rng, prior, n_prior)
        G = reduce(hcat, forward(θ[:, j], rng) for j in 1:n_prior)
        keep = finite_columns(G)
        length(keep) < n_prior && @warn "Dropped $(n_prior - length(keep)) prior samples with non-finite statistics"
        (θ[:, keep], G[:, keep])
    end

    for k in selected_ks(post.k_values)
        ki = findfirst(==(k), post.pf_k_values)
        isnothing(ki) && (@warn "No pushforward for k=$(k); skipping"; continue)
        post_dist = post.posteriors_by_k[k]
        G_post = Matrix{Float64}(post.pf_output[:, :, ki]')
        G_post = G_post[:, finite_columns(G_post)]

        # posterior θ draws, for the median / 15-85% error bar in the θ panel (G comes from the saved pushforward)
        θ_post = transform_unconstrained_to_constrained(post_dist, sample(MersenneTwister(3), post_dist, size(G_post, 2)))

        fig = posterior_ribbons_l63(;
            θ_truth = prob.truth_θ, θ_prior = θ_prior, θ_post = θ_post,
            y = prob.y, G_prior = G_prior, G_post = G_post,
            param_names = prob.param_names, output_names = prob.output_names,
            R = prob.R,
        )
        @info "Saved figure" save_posterior_figure(fig, OUTPUT_DIR, "posterior_pushforward_$(figure_tag(path))_k$(k)")
    end
end

function main()
    isempty(ARGS) && error("usage: plot_l63_posterior_pushforward.jl <posterior.jld2> [...]   (see the header of this file)")
    foreach(plot_file, ARGS)
end

main()

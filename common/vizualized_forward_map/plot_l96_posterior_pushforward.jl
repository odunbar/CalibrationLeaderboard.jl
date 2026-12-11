# Lorenz 96 prior vs posterior, pushed through the forward map (no fitting algorithm is run).
#
#   PRELIM_FILE=<l96_computed_preliminaries_<case>.jld2 of the run> \
#   julia --project=common/vizualized_forward_map common/vizualized_forward_map/plot_l96_posterior_pushforward.jl <posterior.jld2> [...]
#
# <posterior.jld2> is a per-cell CES posterior file that already holds the posterior pushforward (written by
# uq_experiments/calibrate_emulate_sample/pushforward_from_posterior_l96.jl). The case (const-force / vec-force / flux-force) is read
# from the file name. Only the needed keys are read from it. Options:
#   PRELIM_FILE  x0, y, R, ic_cov_sqrt of the run that produced the posterior (default: this directory's cache, which may differ)
#   N_PRIOR=200  number of simulated prior samples
#   K_PLOT=last  which k to draw: last (default), all, or a list like 1,5,10
#   NO_CACHE=1   ignore and refresh the cache of forward runs (output/cache/, see viz_posterior.jl)
# Shows the forcing F(i) -> G(θ) = window mean & std per site, as in plot_l96_forward_map.jl. The prior (grey) and posterior (green)
# are drawn as their median (thick line) with a 15-85% ribbon (no individual samples); the R-whitened coverage of the truth is logged; the truth / y is black (no σ band).
# No trajectories, no initial-condition variants.
# Writes output/posterior_pushforward_<file name>_k<k>.png/.pdf

include(joinpath(@__DIR__, "l96_problem.jl"))
include(joinpath(@__DIR__, "viz_posterior.jl"))

function plot_file(path::AbstractString)
    @info "Lorenz 96 posterior pushforward: $(basename(path))"
    case = findfirst(c -> occursin(c, basename(path)), L96_CASES)
    case === nothing && error("cannot tell the forcing case from the file name $(basename(path)); expected one of $(L96_CASES)")
    case = L96_CASES[case]
    n_prior = parse(Int, get(ENV, "N_PRIOR", "200"))

    prob = with_preliminaries(l96_setup(case))
    post = load_posterior_file(path)
    (isnothing(post.pf_forcing)) && error("$(path) has no pushforward_forcing_samples; run pushforward_from_posterior_l96.jl first")
    F_truth = Float64.(something(post.truth_forcing, forcing_profile(prob.phi_truth, prob.x0)))

    # --- prior pushforward: forcing and G(θ) of the same draws (column j = draw j); cached, see viz_posterior.jl ---
    F_prior, G_prior = l96_prior_pushforward(prob, case, something(post.priors, prob.prior), n_prior)

    for k in selected_ks(post.k_values)
        ki = findfirst(==(k), post.pf_k_values)
        isnothing(ki) && (@warn "No pushforward for k=$(k); skipping"; continue)
        # posterior forcing and G come from the same pushforward draws (column j = draw j)
        G_post = Matrix{Float64}(post.pf_output[:, :, ki]')
        F_post = Matrix{Float64}(post.pf_forcing[:, :, ki]')
        kp = finite_columns(G_post)
        G_post, F_post = G_post[:, kp], F_post[:, kp]

        fig = posterior_ribbons_l96(;
            F_truth = F_truth, F_prior = F_prior, F_post = F_post,
            y = prob.y, G_prior = G_prior, G_post = G_post,
            label = L96_TITLE_LABEL[case],
            R = prob.R,
        )
        @info "Saved figure" save_posterior_figure(fig, OUTPUT_DIR, "posterior_pushforward_$(figure_tag(path))_k$(k)")
    end
end

function main()
    isempty(ARGS) && error("usage: plot_l96_posterior_pushforward.jl <posterior.jld2> [...]   (see the header of this file)")
    foreach(plot_file, ARGS)
end

main()

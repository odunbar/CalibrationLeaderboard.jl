# Lorenz 96 initial ensemble members and the final value of an optimizer, pushed through the forward map (no algorithm is run).
#
#   PRELIM_FILE=<l96_computed_preliminaries_<case>.jld2 of the run> \
#   julia --project=common/vizualized_forward_map common/vizualized_forward_map/plot_optimizer_pushforward.jl [<result.jld2> ...]
#
# <result.jld2> is the result file of an opt_experiments run (default: a KGMM-LM L96 spatial run of score_based_lm). Only its
# `final_params` (the optimizer's final parameter) and `final_output` (G of the final parameter) are read. The case (const-force /
# vec-force / flux-force) is read from the file name. Options:
#   PRELIM_FILE  x0, y, R, ic_cov_sqrt of the run (default: this directory's cache, which may differ)
#   N_PRIOR=200  number of simulated prior samples (the prior pushforward is cached, and shared with the posterior plots)
#   N_INIT=1     number of initial ensemble members drawn (default: a single grey realization)
#   NO_CACHE=1   ignore and refresh the cache of forward runs (output/cache/, see viz_posterior.jl)
#
# The initial ensemble members shown are samples of the prior (the prior pushforward already simulated for the posterior plots), used
# as a stand-in for the optimizer's own initial ensemble, which is not saved in the result file: they are draws from the same
# prior, not the run's own members. The optimum is the truth F / y (black); the final value is orange. No trajectories.
# Shows the forcing F(i) -> G(θ) = window mean & std per site, as in plot_l96_forward_map.jl.
# Writes output/optimizer_pushforward_<file name>.png/.pdf

include(joinpath(@__DIR__, "l96_problem.jl"))
include(joinpath(@__DIR__, "viz_posterior.jl"))   # prior pushforward helper + cache
include(joinpath(@__DIR__, "viz_optimizer.jl"))

const DEFAULT_RESULT = joinpath(@__DIR__, "..", "..", "opt_experiments", "score_based_lm", "output",
    "l96_sblm_kgmm_serial_result_vec-force_10_1p0_1_2099-01-02.jld2")

function plot_file(path::AbstractString)
    @info "Lorenz 96 optimizer pushforward: $(basename(path))"
    case = findfirst(c -> occursin(c, basename(path)), L96_CASES)
    case === nothing && error("cannot tell the forcing case from the file name $(basename(path)); expected one of $(L96_CASES)")
    case = L96_CASES[case]
    n_prior = parse(Int, get(ENV, "N_PRIOR", "200"))
    n_init = parse(Int, get(ENV, "N_INIT", "1"))

    prob = with_preliminaries(l96_setup(case))
    res = jldopen(path, "r") do f
        for k in ("final_params", "final_output")
            k in keys(f) || error("$(path) has no key \"$(k)\"")
        end
        (final_params = f["final_params"], final_output = f["final_output"])
    end

    # initial ensemble stand-ins: the first draws of the (cached) prior pushforward
    F_prior, G_prior = l96_prior_pushforward(prob, case, prob.prior, n_prior)
    n_show = min(n_init, size(F_prior, 2))
    F_final = forcing_profile(prob.build(res.final_params), prob.x0)

    fig = optimizer_pushforward_l96(;
        F_truth = forcing_profile(prob.phi_truth, prob.x0),
        F_init = F_prior[:, 1:n_show], F_final = F_final,
        y = prob.y, G_init = G_prior[:, 1:n_show], G_final = Float64.(res.final_output),
        label = L96_TITLE_LABEL[case],
    )
    @info "Saved figure" save_posterior_figure(fig, OUTPUT_DIR, "optimizer_pushforward_$(figure_tag(path))")
end

main() = foreach(plot_file, isempty(ARGS) ? [DEFAULT_RESULT] : ARGS)

main()

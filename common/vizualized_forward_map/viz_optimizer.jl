# Optimizer panels in the style of the forward-map figures (plot_l96_forward_map.jl): a few initial ensemble members and the
# final value of an optimizer, against the truth.
#
# Model-agnostic: arrays only (no forward map, no algorithm is run). Used by plot_optimizer_pushforward.jl in this directory.
#
# Conventions
#   * Initial ensemble members: thin grey curves (the grey of the prior in the posterior figures).
#   * Final value of the optimizer: a thick orange curve (PARAM colour of the forward-map figures).
#   * Truth / data y: plain black, no σ band. No trajectories and no initial-condition variants.
#
# Including this file does not change the global plot defaults: each figure is built inside `Plots.with(; VIZ_DEFAULTS...)`.

@isdefined(VIZ_DEFAULTS) || include(joinpath(@__DIR__, "viz_common.jl"))
include(joinpath(@__DIR__, "viz_layout.jl"))   # Forcing | Dynamics | Observed statistics frame (framed_figure), fonts, lw

const OPT_FINAL_COLOR = ALT_PARAM_COLOR   # final optimizer value
const OPT_INIT_COLOR = MUTED_COLOR        # initial ensemble members

"""
    optimizer_pushforward_l96(; F_truth, F_init, F_final, y, G_init, G_final, label = "L96")

Forcing F(i) -> G(θ) (window mean and window std per site), as in plot_l96_forward_map.jl, in the frame of `framed_figure`
(Forcing | Dynamics | Observed statistics). The initial ensemble members (grey, thin) and the final value (orange, thick) are drawn
against the truth F and the data y (black). `label` names the forcing case (y label of the first panel). `F_init` is
(n_forcing x n_members), `G_init` is (2nx x n_members); `F_final`, `G_final` are vectors of length n_forcing and 2nx (mean block, then
std block). Returns the figure.
"""
function optimizer_pushforward_l96(;
    F_truth::AbstractVector, F_init::AbstractMatrix, F_final::AbstractVector,
    y::AbstractVector, G_init::AbstractMatrix, G_final::AbstractVector,
    label::AbstractString = "L96",
)
    nx = length(y) ÷ 2
    sites_F, sites = 1:length(F_truth), 1:nx
    n_init = size(F_init, 2)
    Plots.with(; GRID_DEFAULTS...) do
        function init_lines!(p, x, M)
            for j in 1:size(M, 2)
                plot!(p, x, M[:, j]; color = OPT_INIT_COLOR, linewidth = lw(1.4), alpha = 0.9, label = false)
            end
        end
        # --- input: forcing profiles ---
        p_force = plot(; xlabel = "site i", ylabel = label, legend = false)
        init_lines!(p_force, sites_F, F_init)
        plot!(p_force, sites_F, F_final; color = OPT_FINAL_COLOR, linewidth = lw(3.5), label = false)
        plot!(p_force, sites_F, F_truth; color = INK_COLOR, linewidth = lw(2.5), label = false)

        # --- output: window mean and std per site ---
        function output_panel(rows, name)
            p = plot(; xlabel = "site i", ylabel = name, legend = false)
            init_lines!(p, sites, G_init[rows, :])
            plot!(p, sites, G_final[rows]; color = OPT_FINAL_COLOR, linewidth = lw(3.5), label = false)
            plot!(p, sites, y[rows]; color = INK_COLOR, linewidth = lw(2.5), label = false)
            p
        end
        framed_figure([p_force], [output_panel(1:nx, "window mean"), output_panel((nx + 1):(2 * nx), "window std")], ["L96"];
            legend_entries = [
                (n_init == 1 ? "initial member" : "$(n_init) initial members", OPT_INIT_COLOR, 1.4, 0.9),
                ("final value", OPT_FINAL_COLOR, 3.5, 1.0),
                ("true forcing and observed data", INK_COLOR, 2.5, 1.0),
            ])
    end
end

# test6_plot.jl — figure for test6_eig_optimiser_refit.jl: does the EIG the optimiser gains on its own posterior points carry over to newly drawn points?
#
# One figure per case (no figure title), two panels sharing one y-axis, one dot per (seed, iteration) stage:
#   left  ("optimizer validation set")  % change in EIG, final vs start, on the optimiser's own n_eig points (in-sample)       (eig_final_opt − eig_start_opt) / |eig_start_opt|
#   right ("unseen validation set")     the same % change on newly drawn test points (mean over the held-out sets)             (eig_final_fresh − eig_start_fresh) / |eig_start_fresh|
# x axis: optimiser evaluations (forward passes of the objective, incl. those inside gradients) until it stopped, from 0 to the common call limit.
# All variants are cut at the same number of evaluations = the smallest refit call limit among them (override: DIAG_CALL_LIMIT, which must be a saved checkpoint, e.g. 8000).
# A stage that was still running at that limit is read from the checkpoint at the limit (best batch so far) and drawn as an open diamond at x = limit; the table uses the same values.
# Colour = variant; filled circle = the optimiser's own criteria stopped it, open diamond = it hit the call limit (the legend lists only the variants). Dashed line = 0 (no change in EIG).
#
# Reads diagnostics/output/test6_eig_refit_<case>_<variant>_<date>[_<tag>].jld2 (both EIG variants if present; the latest date per variant).
#   EXPERIMENT=l96_vec,l96_flux (default: every case with a file)   DIAG_VARIANTS=iekf_eig (default: tmcmc_eig,iekf_eig,eks_eig; a variant without a file is skipped)   DIAG_TAG=<tag> (default: files without a tag)   DIAG_DATES=iekf_eig=2026-10-19,tmcmc_eig=2026-10-16
#
#   julia --project=. diagnostics/test6_plot.jl
# Output: diagnostics/output/test6_eig_refit_<case>[_<variants, if DIAG_VARIANTS is set>][_<tag>].{png,pdf}
#         diagnostics/output/test6_eig_refit_combined[_<variants>][_<tag>].{png,pdf} — all cases stacked (rows L96, L63, L96 spatial, L96 NN), columns in-sample | out-of-sample
#         diagnostics/output/test6_eig_refit_table[_<variants>][_<tag>].tex — LaTeX table (booktabs) of the mean and std over stages of the % EIG gain, in-sample and out-of-sample,
#         one row per case with IEKF, EKS and TMCMC as columns, two rows per case (in-sample, out-of-sample; "--" where a variant has no data), and an overfit? flag (DIAG_OVERFIT_RATIO, default 0.5); the same statistics as the dots in the figures (every stage of the refit, all seeds and N_ens pooled).

using JLD2
using Plots
using Printf
using Statistics

const OUT = joinpath(@__DIR__, "output")
const CASES = Dict("l63" => "l63", "l96_const" => "l96_const-force", "l96_vec" => "l96_vec-force", "l96_flux" => "l96_flux-force")
const COLORS = Dict("tmcmc_eig" => "#2a78d6", "iekf_eig" => "#eb6834", "eks_eig" => "#1baf7a")
const LABELS = Dict("tmcmc_eig" => "TMCMC", "iekf_eig" => "IEKF", "eks_eig" => "EKS")
const TAG = get(ENV, "DIAG_TAG", "")
const VARIANTS = haskey(ENV, "DIAG_VARIANTS") ? String.(split(ENV["DIAG_VARIANTS"], ",")) : ["tmcmc_eig", "iekf_eig", "eks_eig"]
const DATES = Dict{String, String}(String(first(kv)) => String(last(kv)) for kv in (split(p, "=") for p in split(get(ENV, "DIAG_DATES", ""), ","; keepempty = false)))

function find_file(case, variant)
    stem = CASES[case]
    re = Regex("^test6_eig_refit_$(stem)_$(variant)_(\\d{4}-\\d{2}-\\d{2})$(isempty(TAG) ? "" : "_" * TAG)\\.jld2\$")
    hits = [(m.captures[1], f) for f in readdir(OUT) for m in [match(re, f)] if m !== nothing]
    haskey(DATES, variant) && filter!(h -> h[1] == DATES[variant], hits)
    return isempty(hits) ? nothing : joinpath(OUT, sort(hits)[end][2])
end

const CASE_ORDER = ["l63", "l96_const", "l96_vec", "l96_flux"]
stage_pct(d, startkey, finalkey) = 100 .* (d[finalkey] .- d[startkey]) ./ abs.(d[startkey])   # % change in EIG per stage

"""
    at_limit(d, L) -> (; x, yin, yout, conv)

One variant's stages as they stood after at most `L` optimizer evaluations, so that variants refit with different call limits are comparable.
A stage that stopped within `L` calls is unchanged. A stage still running at `L` is read from the checkpoint at `L` (best batch so far, scored on the
optimiser's points and on the held-out sets exactly like the final batch), plotted at x = L and counted as not converged (limit hit).
"""
function at_limit(d, L)
    ncalls = d["n_calls"]
    yin, yout = stage_pct(d, "eig_start_opt", "eig_final_opt"), stage_pct(d, "eig_start_fresh", "eig_final_fresh")
    running = ncalls .> L
    if any(running)
        i = findfirst(==(L), Int.(d["ckpts"]))
        i === nothing && error("test6_plot: no checkpoint at $L evaluations (checkpoints: $(Int.(d["ckpts"]))); set DIAG_CALL_LIMIT to one of them")
        pct(start, v) = 100 .* (v .- start) ./ abs.(start)
        yin[running] .= pct(d["eig_start_opt"], d["ck_insample"][:, i])[running]
        yout[running] .= pct(d["eig_start_fresh"], d["ck_heldout"][:, i])[running]
    end
    return (; x = min.(ncalls, L), yin, yout, conv = (d["converged"] .> 0.5) .& .!running)
end
table_rows = NamedTuple[]
table_settings = Dict{String, Any}()
panel_makers = Dict{String, Function}()   # case => (which; kwargs...) -> panel, reused for the combined figure
panel_yrange = Dict{String, Tuple{Float64, Float64}}()   # case => y extent over both panels (so a row of the combined figure shares one y axis)

cases = haskey(ENV, "EXPERIMENT") ? String.(split(ENV["EXPERIMENT"], ",")) : collect(keys(CASES))
for case in sort(cases; by = c -> something(findfirst(==(c), CASE_ORDER), length(CASE_ORDER) + 1))
    data = Dict{String, Dict}()
    for v in VARIANTS
        f = find_file(case, v)
        f === nothing || (data[v] = JLD2.load(f))
    end
    if isempty(data)
        @info "test6_plot: no test6 output for $case (tag '$TAG') in $OUT — run test6_eig_optimiser_refit.jl first"
        continue
    end
    # every variant is shown up to the same number of optimizer evaluations: the smallest call limit among the variants (or DIAG_CALL_LIMIT)
    call_limit = haskey(ENV, "DIAG_CALL_LIMIT") ? parse(Int, ENV["DIAG_CALL_LIMIT"]) : minimum(Int(d["settings"]["call_limit"]) for d in values(data))
    cut = Dict(v => at_limit(d, call_limit) for (v, d) in data)

    xstep = call_limit <= 10_000 ? 2000 : 5000
    function panel(which; title = "", legend, xlabel = "total optimizer evaluations", ylims = :auto)
        p = plot(; title, titlefontsize = 15, xlabel, guidefontsize = 16, tickfontsize = 12, legendfontsize = 12,
                 xlims = (0, 1.02 * call_limit), ylims, xticks = collect(0:xstep:call_limit), grid = false, legend, framestyle = :box)
        for (v, d) in sort(collect(data); by = first)
            y = getfield(cut[v], which)
            x = cut[v].x
            conv = cut[v].conv
            ok = isfinite.(x) .& isfinite.(y)
            for (sel, marker, fill, lab) in ((ok .& conv, :circle, 1.0, get(LABELS, v, v)), (ok .& .!conv, :diamond, 0.0, nothing))
                any(sel) || continue
                scatter!(p, x[sel], y[sel]; color = COLORS[v], marker, markersize = 5, markerstrokewidth = 1.2, markerstrokecolor = COLORS[v],
                         markeralpha = fill == 1.0 ? 0.7 : 1.0, markercolor = fill == 1.0 ? COLORS[v] : :white, label = lab === nothing ? false : lab)
            end
        end
        hline!(p, [0.0]; color = :black, ls = :dash, lw = 1, label = false)
        return p
    end
    panel_makers[case] = panel
    ys = [getfield(cut[v], w)[isfinite.(cut[v].x)] for v in keys(cut) for w in (:yin, :yout)]
    ys = filter(isfinite, reduce(vcat, ys))
    pad = 0.05 * (max(maximum(ys), 0) - min(minimum(ys), 0))
    panel_yrange[case] = (min(minimum(ys), 0) - pad, max(maximum(ys), 0) + pad)
    p1 = panel(:yin; title = "optimizer validation set", legend = :topleft)
    p2 = panel(:yout; title = "unseen validation set", legend = false)
    plot!(p1; ylabel = "% change in EIG")
    fig = plot(p1, p2; layout = (1, 2), link = :y, size = (1400, 600), dpi = 140, left_margin = 9Plots.mm, bottom_margin = 8Plots.mm, right_margin = 6Plots.mm, top_margin = 3Plots.mm)
    stem = "test6_eig_refit_$(CASES[case])$(haskey(ENV, "DIAG_VARIANTS") ? "_" * join(VARIANTS, "_") : "")$(isempty(TAG) ? "" : "_" * TAG)"
    savefig(fig, joinpath(OUT, stem * ".png"))
    savefig(fig, joinpath(OUT, stem * ".pdf"))
    for v in VARIANTS
        haskey(data, v) || continue
        d = data[v]
        ok = isfinite.(cut[v].x)
        yin = filter(isfinite, cut[v].yin[ok])
        yout = filter(isfinite, cut[v].yout[ok])
        push!(table_rows, (; case, variant = v, n = length(yin), in_mean = mean(yin), in_std = std(yin), out_mean = mean(yout), out_std = std(yout)))
        merge!(table_settings, Dict("call_limit" => min(call_limit, get(table_settings, "call_limit", call_limit)), "n_eig" => d["settings"]["n_eig"], "n_fresh" => d["settings"]["n_fresh"]))
    end
    println("Saved ", joinpath(OUT, stem), ".{png,pdf}  (", join(["$v: $(length(d["k"])) stages" for (v, d) in sort(collect(data); by = first)], ", "), ")")
end

# ---- combined figure: one row per experiment (row label on the left), in-sample | out-of-sample, y axis shared within a row ----
const FIG_NAMES = Dict("l96_const" => "L96", "l63" => "L63", "l96_vec" => "L96 spatial", "l96_flux" => "L96 NN")
const FIG_ORDER = ["l96_const", "l63", "l96_vec", "l96_flux"]
fig_cases = filter(c -> haskey(panel_makers, c), FIG_ORDER)
if !isempty(fig_cases)
    n = length(fig_cases)
    plots = Plots.Plot[]
    for (k, case) in enumerate(fig_cases)
        label = plot(; framestyle = :none, grid = false, legend = false, xlims = (0, 1), ylims = (0, 1), left_margin = 0Plots.mm, right_margin = 0Plots.mm)
        annotate!(label, 0.5, 0.5, text(get(FIG_NAMES, case, case), 20, :center, rotation = 90))
        last_row = k == n
        mk = panel_makers[case]
        xl = last_row ? "total optimizer evaluations" : ""
        p1 = mk(:yin; title = k == 1 ? "optimizer validation set" : "", legend = k == 1 ? :topright : false, xlabel = xl, ylims = panel_yrange[case])
        p2 = mk(:yout; title = k == 1 ? "unseen validation set" : "", legend = false, xlabel = xl, ylims = panel_yrange[case])
        plot!(p1; ylabel = "% change in EIG")
        append!(plots, [label, p1, p2])
    end
    lay = Plots.grid(n, 3; widths = [0.04, 0.48, 0.48])
    big = plot(plots...; layout = lay, size = (1400, 420 * n), dpi = 140, left_margin = 9Plots.mm, bottom_margin = 6Plots.mm, right_margin = 6Plots.mm, top_margin = 3Plots.mm)
    big_stem = "test6_eig_refit_combined$(haskey(ENV, "DIAG_VARIANTS") ? "_" * join(VARIANTS, "_") : "")$(isempty(TAG) ? "" : "_" * TAG)"
    savefig(big, joinpath(OUT, big_stem * ".png"))
    savefig(big, joinpath(OUT, big_stem * ".pdf"))
    println("Saved ", joinpath(OUT, big_stem), ".{png,pdf}  (rows: ", join([get(FIG_NAMES, c, c) for c in fig_cases], ", "), ")")
end

# ---- LaTeX table: mean ± std over stages of the % EIG gain, in-sample and out-of-sample, IEKF, TMCMC and EKS posteriors side by side, plus an overfit flag ----
# overfit? = Yes if, for any available sampler, the mean out-of-sample gain is below OVERFIT_RATIO (default 0.5) times the mean in-sample gain.
if !isempty(table_rows)
    OVERFIT_RATIO = parse(Float64, get(ENV, "DIAG_OVERFIT_RATIO", "0.5"))
    TABLE_ORDER = ["l96_const", "l63", "l96_vec", "l96_flux"]
    TABLE_NAMES = Dict("l96_const" => "L96", "l63" => "L63", "l96_vec" => "L96 spatial", "l96_flux" => "L96 flux")
    present = unique(r.case for r in table_rows)
    table_cases = vcat(filter(in(present), TABLE_ORDER), filter(!in(TABLE_ORDER), present))
    find_row(case, v) = (i = findfirst(r -> r.case == case && r.variant == v, table_rows); i === nothing ? nothing : table_rows[i])
    pm(r, a, b) = r === nothing ? "--" : @sprintf("\$%.1f \\pm %.1f\$", getfield(r, a), getfield(r, b))
    overfit(case) = any(r -> r.out_mean < OVERFIT_RATIO * r.in_mean, filter(!isnothing, [find_row(case, v) for v in VARIANTS]))
    io = IOBuffer()
    println(io, "\\begin{table}[ht]\n\\centering\n\\begin{tabular}{llcccc}\n\\toprule")
    println(io, "Case & Validation & IEKF & EKS & TMCMC & Overfit? \\\\\n\\midrule")
    for (k, case) in enumerate(table_cases)
        ri, re, rt = find_row(case, "iekf_eig"), find_row(case, "eks_eig"), find_row(case, "tmcmc_eig")
        k > 1 && println(io, "\\midrule")
        println(io, get(TABLE_NAMES, case, replace(case, "_" => "\\_")), " & in-sample & ", pm(ri, :in_mean, :in_std), " & ", pm(re, :in_mean, :in_std), " & ", pm(rt, :in_mean, :in_std), " & ", overfit(case) ? "Yes" : "No", " \\\\")
        println(io, " & out-of-sample & ", pm(ri, :out_mean, :out_std), " & ", pm(re, :out_mean, :out_std), " & ", pm(rt, :out_mean, :out_std), " & \\\\")
    end
    println(io, "\\bottomrule\n\\end{tabular}")
    println(io, "\\caption{Percentage change in expected information gain (EIG) between the start and the end of each batch optimization, mean \$\\pm\$ standard deviation over all stages ",
            "(seeds, iterations and ensemble sizes pooled), with the optimizer limited to $(table_settings["call_limit"]) evaluations. ",
            "IEKF, TMCMC and EKS are the posterior samplers used to sample the batch and validation sets. ",
            "in-sample: EIG on the $(table_settings["n_eig"]) posterior points the optimizer used, out-of-sample: mean EIG over $(table_settings["n_fresh"]) new sets of $(table_settings["n_eig"]) posterior points. ",
            "overfit? = Yes if, for any sampler, the out-of-sample gain is less than $(round(Int, 100 * OVERFIT_RATIO))\\% of the in-sample gain.}")
    println(io, "\\label{tab:eig_gain}\n\\end{table}")
    tex = String(take!(io))
    tex_path = joinpath(OUT, "test6_eig_refit_table$(haskey(ENV, "DIAG_VARIANTS") ? "_" * join(VARIANTS, "_") : "")$(isempty(TAG) ? "" : "_" * TAG).tex")
    write(tex_path, tex)
    println("\nSaved ", tex_path, "\n", tex)
end

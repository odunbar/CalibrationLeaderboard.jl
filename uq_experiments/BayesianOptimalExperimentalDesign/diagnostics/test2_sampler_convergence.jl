# test2_sampler_convergence.jl — TEST 2: have the posterior samplers (ST-MCMC, IEKF) converged?
#
# For ONE instrumented cell, rebuild GP_k at a few iterations and run the samplers on that FROZEN GP (no forward model, no new design points), so any difference
# between runs is pure sampler error: the target density is identical.
#   tmcmc_prod    production settings (cfg.tmcmc_burnin / tmcmc_thin), REPEATS independent runs
#   tmcmc_long    the REFERENCE posterior: the saved output of long_reference.jl (final level, pooled over its runs) when diagnostics/output/long_ref_<tag>.jld2 holds this iteration;
#                 otherwise (no file, or the iteration is not in it) TransitionalMCMC's own defaults (burn-in 20, thin 3) are run, REPEATS runs, as a slow fallback
#   tmcmc_novar   production settings, likelihood WITHOUT the GP predictive variance (isolates what the IEKF ignores)
#   iekf_prod     production IEKF (cfg.iekf_iters × cfg.iekf_step; currently 30 × 0.1, T = 3)
#   iekf_T1       10 × 0.1 and 40 × 0.025 (T = 1, the earlier finite-time setting; two step sizes show discretisation stability)
#   iekf_T3fine   120 × 0.025 (T = 3 with a finer step: discretisation stability of the production setting)
#   eki_dmc_T1    plain EKI (EKP.Inversion) with DataMisfitController(terminate_at = 1) from the same prior ensemble (DIAG_EKI_T=1 by default; comma list, empty to skip)
#   eki_gpnoise_T1 (DIAG_EKI_GPNOISE_T=1) the same EKI, but each GP evaluation is the predictive mean + a draw from the predictive noise (predict_y variance) at that point
#   iekf_dmc_T<T> same IEKF driven by EKP's adaptive DataMisfitController(terminate_at = T) (DIAG_DMC_T=1,100 by default; T = 1 is the Iglesias–Yang posterior time; at most DIAG_DMC_MAXIT = 500 steps, and the T actually reached is printed); steps taken and T reached are printed
# The ensemble-based samplers (iekf_*, eki_*, <type>_stable_T<T>) use DIAG_NPART_EKP = 100 particles (ST-MCMC keeps NPART), so their energy distance is biased up relative to the 1000-draw floor:
#   compare it with the small-sample floor (dashed in the figure, `floor_energy_small` in the file: one side thinned to NPART_EKP draws). DIAG_DMC_MAXIT and DIAG_SAMPLER_MAXIT (both default 500) cap the adaptive IEKF/EKI and EKS steps.
#   <type>_stable_T<T>  EKP.Sampler(prior) (ALDI by default; DIAG_SAMPLER_TYPE=eks for the 2019 EKS) with EKSStableScheduler(), run until the accumulated algorithm time reaches T (DIAG_SAMPLER_T=1000 by default, comma list,
#                 empty to skip; at most DIAG_SAMPLER_MAXIT = 500 steps, and the T actually reached is printed)
# Each sampler's sample is compared with the reference (the pooled tmcmc_long draws; with DIAG_SKIP_LONG=1 the pooled tmcmc_prod draws instead, see below):
#   dmean   ‖mean − mean_ref‖ / (√k · spread_ref)         mean shift in reference posterior widths
#   sratio  spread / spread_ref                           < 1 over-confident, > 1 over-dispersed (spread = sqrt(mean variance), whitened coordinates)
#   energy  energy distance to the reference sample
# The MC noise floor is the energy distance between two independent tmcmc_long runs ("floor"). Anything within ≈ the floor of the reference is converged.
# The saved production posterior of the run (a fixed 100-point subsample) is scored the same way ("saved").
#
# The saved reference is looked up at diagnostics/output/long_ref_<variant key>_<case>_N<N>_seed<s>_<CALIBRATE_DATE>.jld2 (override: DIAG_LONG_REF=<path>); its log-evidences and status are
# reported, and the floor is the energy distance between its first two runs. Run long_reference.jl first so test2 never has to compute a reference itself.
#
# DIAG_SKIP_LONG=1 skips the (very slow) tmcmc_long runs: the reference becomes the pooled tmcmc_prod draws (REPEATS ≥ 2 runs), the floor the energy distance between two tmcmc_prod runs,
# and tmcmc_prod is scored as run 1 against the pool of the others. This is a weaker check (a production-setting reference can share the production sampler's bias), meant for a quick pass over
# many cells; the mean Metropolis acceptance rate and stage count of the production ST-MCMC are recorded in both modes (batched implementation only). DIAG_BETA2=<β²> changes the
# production ST-MCMC proposal scale (default 0.01, the package's), to test whether a poor floor is a step-size problem.
#
# DIAG_EKI_ONLY=1 (implies DIAG_SKIP_LONG=1 unless DIAG_LONG=1, which keeps the tmcmc_long reference; output suffix _ekilong): run only tmcmc_prod (needed as the reference and for the floor) and the eki_dmc_T<T> samplers (DIAG_EKI_T, default 1); no tmcmc_novar, no IEKF
# variants. Output suffix _ekionly.
#
# DIAG_SUBSET=1: a cheap re-score of five methods, none of the slow ones rerun: tmcmc_long (the saved long_reference), tmcmc_prod and iekf_prod (read from the saved draws of an earlier full test2 run,
# DIAG_REUSE=<that test2_*.jld2>, default diagnostics/output/test2_<tag>.jld2) and the two EKP samplers, which ARE run (eki_dmc_T<DIAG_EKI_T> and <DIAG_SAMPLER_TYPE>_stable_T<DIAG_SAMPLER_T>; use
# DIAG_SAMPLER_TYPE=eks DIAG_SAMPLER_T=100 DIAG_EKI_T=1). Every method is scored on NPART_EKP = 100 draws (tmcmc_prod: its first run thinned to 100; tmcmc_long: its first run thinned to 100, against the pool of the
# other runs), against the full pooled tmcmc_long reference. Iterations default to those of the reused file. No tmcmc_novar, no other IEKF variants, no "saved". Output suffix _subset.
#
# Local (from the method directory):
#   EXPERIMENT=l63 BOED_VARIANT=tmcmc|iekf (default tmcmc; the -eig variants are rejected) CALIBRATE_DATE=2099-01-01 DIAG_N_ENS=10 julia --project=. -t 8 diagnostics/test2_sampler_convergence.jl
# Knobs: DIAG_ITERS=1,5,10 (iterations to test, default first/middle/last), DIAG_REPEATS=3, DIAG_NPART=<particles> (default cfg.n_posterior_samples),
#        DIAG_TMCMC=package|threaded|batched (ST-MCMC implementation, default batched; see offline_tmcmc.jl: same algorithm, ~20x faster on l96_vec/flux than the package).
# The .jld2 also holds `saved_samples[k]` (per tested iteration k: "samples" => every scored sampler's draws, k_in x n Float32; "reference_runs" => the reference's separate runs, pool = hcat of them; "ref" => its name),
# so scores can be recomputed or replotted without rerunning (test2_rescore.jl does this and checks the stored scores). DIAG_SAVE_N (default 3000) caps the columns kept per array.
# Output: diagnostics/output/test2_<variant key>_<case>_N<N>_seed<s>_<date>[_nolong][_beta2<β²>].jld2 and .png

using Plots
# test2 assesses the posterior-sampler configurations only. The -eig variants (tmcmc_eig, iekf_eig) use the same samplers as tmcmc / iekf and differ only in how the next batch is acquired,
# so they are not tested here: BOED_VARIANT defaults to tmcmc and an -eig variant is an error.
get!(ENV, "BOED_VARIANT", "tmcmc")
occursin("eig", ENV["BOED_VARIANT"]) && error("test2 does not run the -eig variants (got BOED_VARIANT=$(ENV["BOED_VARIANT"])); use tmcmc or iekf, whose sampler is identical")
include(joinpath(@__DIR__, "offline_common.jl"))

S = load_offline_cell()
D, cfg = S.D, S.cfg
prob = proxy_problem(D)
K = length(D["iter"])
k_in = prob.prior_basis.k_R
SUBSET = get(ENV, "DIAG_SUBSET", "0") == "1"   # re-score tmcmc_long / tmcmc_prod / iekf_prod from saved draws, run only the EKI and sampler (EKS/ALDI) methods
REUSE_PATH = get(ENV, "DIAG_REUSE", joinpath(OFFLINE_OUT, "test2_$(method_key)_$(case_stem(OFFLINE_CASE))_N$(S.N_ens)_seed$(S.seed)_$(cfg.calibrate_date).jld2"))   # the earlier full run whose tmcmc_prod / iekf_prod draws SUBSET reuses
REUSE = SUBSET ? (isfile(REUSE_PATH) ? JLD2.load(REUSE_PATH) : error("DIAG_SUBSET=1 needs the saved draws of an earlier full test2 run; no file at $REUSE_PATH (set DIAG_REUSE)")) : nothing
SUBSET && !haskey(REUSE, "saved_samples") && error("$REUSE_PATH has no saved_samples; rerun the full test2")
ITERS = haskey(ENV, "DIAG_ITERS") ? parse.(Int, split(ENV["DIAG_ITERS"], ",")) : SUBSET ? Vector{Int}(REUSE["iters"]) : unique([1, cld(K, 2), K])
SUBSET && !issubset(ITERS, REUSE["iters"]) && error("iterations $ITERS are not all in the reused file ($(REUSE["iters"]))")
REPEATS = parse(Int, get(ENV, "DIAG_REPEATS", "3"))
NPART = parse(Int, get(ENV, "DIAG_NPART", string(cfg.n_posterior_samples)))
NPART_EKP = parse(Int, get(ENV, "DIAG_NPART_EKP", "100"))   # ensemble size of the EKP-based samplers (iekf_*, eki_*, the EKS/ALDI sampler); ST-MCMC keeps NPART. 1000 reproduces the earlier runs
EKI_ONLY = get(ENV, "DIAG_EKI_ONLY", "0") == "1"   # only tmcmc_prod (the reference) and the EKI+DataMisfitController samplers; no novar, no IEKF variants
LONG = get(ENV, "DIAG_LONG", "0") == "1"   # with DIAG_EKI_ONLY: keep tmcmc_long as the reference (output suffix _ekilong)
SKIP_LONG = (EKI_ONLY && !LONG) || get(ENV, "DIAG_SKIP_LONG", "0") == "1"
SKIP_LONG && REPEATS < 2 && error("DIAG_SKIP_LONG=1 needs DIAG_REPEATS ≥ 2 (the floor and the tmcmc_prod score are between independent runs)")
BETA2 = parse(Float64, get(ENV, "DIAG_BETA2", "0.01"))
DMC_MAXIT = parse(Int, get(ENV, "DIAG_DMC_MAXIT", "500"))   # step cap of the adaptive (DataMisfitController) IEKF / EKI runs
DMC_TS = EKI_ONLY || SUBSET ? Float64[] : parse.(Float64, split(get(ENV, "DIAG_DMC_T", "1,100"), ","))
REFNAME = SKIP_LONG ? "tmcmc_prod" : "tmcmc_long"
LONG_REF_PATH = get(ENV, "DIAG_LONG_REF", joinpath(OFFLINE_OUT, "long_ref_$(method_key)_$(case_stem(OFFLINE_CASE))_N$(S.N_ens)_seed$(S.seed)_$(cfg.calibrate_date).jld2"))
SUBSET && (SKIP_LONG || EKI_ONLY) && error("DIAG_SUBSET=1 scores against the saved tmcmc_long reference; do not combine with DIAG_SKIP_LONG / DIAG_EKI_ONLY")
LONG_REF = !SKIP_LONG && isfile(LONG_REF_PATH) ? JLD2.load(LONG_REF_PATH) : nothing   # saved reference from long_reference.jl (rewritten after every wave, so "iters" lists the finished ones)
# two file formats: the current one (status, levels, settings, final_burnin) and the earlier fixed-length one (burnin, thin, npart, logev[repeat, wave]; no convergence record)
LONG_REF_NEW = LONG_REF !== nothing && haskey(LONG_REF, "status")
LONG_REF_NPART = LONG_REF === nothing ? NPART : LONG_REF_NEW ? LONG_REF["settings"]["npart"] : get(LONG_REF, "npart", NPART)
SUBSET && LONG_REF === nothing && error("DIAG_SUBSET=1 needs the saved long reference at $LONG_REF_PATH (run long_reference.jl)")
SKIP_LONG || println("long reference: ", LONG_REF === nothing ? "no file at $LONG_REF_PATH; tmcmc_long will be RUN (slow), run long_reference.jl to avoid this" :
                     "reading $LONG_REF_PATH (iterations $(LONG_REF["iters"]), " * (LONG_REF_NEW ? "statuses $(LONG_REF["status"]))" : "earlier fixed-length format, burn-in $(get(LONG_REF, "burnin", "?")), no convergence record)"))
LONG_REF_NPART == NPART || println("  note: saved reference has $LONG_REF_NPART particles per run, this test uses NPART=$NPART")
println("test2: EKP-based samplers use $NPART_EKP particles (ST-MCMC $NPART); DMC step cap $(get(ENV, "DIAG_DMC_MAXIT", "500")), EKS step cap $(get(ENV, "DIAG_SAMPLER_MAXIT", "500"))")
println("test2: $(method_key) $(OFFLINE_CASE) N_ens=$(S.N_ens) seed=$(S.seed); iterations $ITERS; $REPEATS repeats × $NPART particles; k_in=$k_in; reference=$REFNAME; β²=$BETA2; ST-MCMC implementation: $TMCMC_IMPL ($(Threads.nthreads()) threads)")

# All ST-MCMC runs go through offline_tmcmc (offline_tmcmc.jl): DIAG_TMCMC = package | threaded | batched (default batched). `tmcmc_novar` is the same
# sampler without the GP predictive variance in the likelihood.
run_tmcmc_novar(prob, gps, n, rng; burnin, thin) = offline_tmcmc(prob, gps, n, rng; burnin = burnin, thin = thin, with_var = false)

spreadof(X) = sqrt(mean(var(X; dims = 2)))
iekf_runs = EKI_ONLY || SUBSET ? Tuple[] : [("iekf_prod", cfg.iekf_iters, cfg.iekf_step), ("iekf_T1_10x0.1", 10, 0.1), ("iekf_T1_40x0.025", 40, 0.025), ("iekf_T3fine_120x0.025", 120, 0.025)]
EKI_TS = parse.(Float64, filter(!isempty, split(get(ENV, "DIAG_EKI_T", "1"), ",")))
GPN_TS = parse.(Float64, filter(!isempty, split(get(ENV, "DIAG_EKI_GPNOISE_T", ""), ",")))   # EKI whose evaluations carry GP predictive noise (offline_iekf.jl `gp_noise`)
SAMPLER_TS = parse.(Float64, filter(!isempty, split(get(ENV, "DIAG_SAMPLER_T", "1000"), ",")))   # EKP.Sampler(prior) + EKSStableScheduler() run to algorithm time T (empty to skip)
SAMPLER_TYPE = get(ENV, "DIAG_SAMPLER_TYPE", "aldi")   # Sampler's default; "eks" for the Garbuno-Inigo et al. 2019 variant
SAMPLER_MAXIT = parse(Int, get(ENV, "DIAG_SAMPLER_MAXIT", "500"))   # step cap (EKSStableScheduler's Δt is data-dependent; the T reached is printed)
EKS_PROD = get(ENV, "DIAG_EKS_PROD", "0") == "1"   # also run the PRODUCTION EKS (boed_core.run_eks with cfg.eks_*: BOED_VARIANT=eks settings) as "eks_prod"; output suffix _eksprod
sampler_label(T) = "$(SAMPLER_TYPE)_stable_T$(round(Int, T))"
dmc_runs = [[("iekf_dmc_T$(round(Int, T))", T, :gnki, false) for T in DMC_TS]; [(sampler_label(T), T, :sampler, false) for T in SAMPLER_TS]; [("eks_prod", Inf, :eks_prod, false) for _ in 1:(EKS_PROD ? 1 : 0)]; [("eki_dmc_T$(round(Int, T))", T, :eki, false) for T in EKI_TS]; [("eki_gpnoise_T$(round(Int, T))", T, :eki, true) for T in GPN_TS]]
dmc_names = [r[1] for r in dmc_runs]
sampler_names = SUBSET ? ["tmcmc_prod", "tmcmc_long", "iekf_prod", dmc_names...] :
                ["saved", "tmcmc_prod", (SKIP_LONG ? String[] : ["tmcmc_long"])..., (EKI_ONLY ? String[] : ["tmcmc_novar"])..., first.(iekf_runs)..., dmc_names...]
res = Dict(m => fill(NaN, length(sampler_names), length(ITERS)) for m in ("dmean", "sratio", "energy", "fdmean", "fsratio", "fenergy"))
floor_energy = fill(NaN, length(ITERS))
floor_energy_small = fill(NaN, length(ITERS))     # the same estimator with NPART_EKP draws on one side: the floor that applies to the EKP samplers (the estimator is biased up for small n)
floor_energy_f_small = fill(NaN, length(ITERS))
thincols(X, n) = X[:, unique(round.(Int, range(1, size(X, 2); length = min(n, size(X, 2)))))]
floor_energy_f = fill(NaN, length(ITERS))   # the same floor in forcing space
HAS_FORCING = OFFLINE_CASE !== :l63
# Everything needed to recompute or replot the scores without rerunning (see test2_rescore.jl): every scored sample, and the reference as its separate runs (pooled reference = hcat of them;
# the sampler named REFNAME is scored as run 1 against the others, so it is not stored twice). Float32 (relative error ~6e-8); thinned to at most DIAG_SAVE_N evenly spaced columns per array
# only if a sample is larger (default 3000 = the pooled production runs, so nothing is thinned at the default settings: the energy distance, which uses 300 evenly spaced columns, and dmean / sratio
# then recompute to Float32 rounding). Size: ~(n_samplers x 1000 + 3000) x k_in x 4 bytes per iteration, ~1 MB for k_in = 26.
SAVE_N = parse(Int, get(ENV, "DIAG_SAVE_N", "3000"))
saved_samples = Dict{Int, Dict{String, Any}}()
subcols(X, n = SAVE_N) = Float32.(X[:, unique(round.(Int, range(1, size(X, 2); length = min(n, size(X, 2)))))])
logev = Dict(name => fill(NaN, REPEATS, length(ITERS)) for name in ("tmcmc_prod", "tmcmc_long"))
accept = fill(NaN, REPEATS, length(ITERS))   # mean Metropolis acceptance of tmcmc_prod (batched implementation)
stages = fill(NaN, REPEATS, length(ITERS))   # tempering stages of tmcmc_prod (batched implementation)
dmc_info = Dict(name => fill(NaN, 2, length(ITERS)) for name in dmc_names)   # [steps taken; accumulated time reached]
secs = Dict(name => fill(NaN, length(ITERS)) for name in sampler_names)

for (ik, k) in enumerate(ITERS)
    gps = rebuild_gps(D, k)
    c = selfcheck_gps(gps, D, k)
    println("\n--- iteration $k (n_train=$(Int(D["n_train"][k])); GP self-check Δ log target = $(round(c.rebuilt - c.recorded; sigdigits = 3))) ---")

    longs, prods = Matrix{Float64}[], Matrix{Float64}[]
    ref_idx = LONG_REF === nothing ? nothing : findfirst(==(k), LONG_REF["iters"])
    if ref_idx !== nothing   # saved reference: the final-level runs of long_reference.jl for this iteration
        R = LONG_REF["samples"][ref_idx]
        append!(longs, [Matrix{Float64}(R[:, :, r]) for r in 1:size(R, 3)])
        lr = LONG_REF_NEW ? LONG_REF["levels"][ref_idx][end]["run_logev"] : (haskey(LONG_REF, "logev") ? LONG_REF["logev"][:, ref_idx] : Float64[])
        lr = lr[1:min(length(logev["tmcmc_long"][:, ik]), end)]
        logev["tmcmc_long"][1:length(lr), ik] = lr
        println("  reference: saved long_reference, ", LONG_REF_NEW ? "status $(LONG_REF["status"][ref_idx]), burn-in $(LONG_REF["final_burnin"][ref_idx])" : "earlier fixed-length format, burn-in $(get(LONG_REF, "burnin", "?"))", ", $(length(longs)) runs")
    elseif LONG_REF !== nothing
        println("  reference: iteration $k is not in the saved long_reference (iterations $(LONG_REF["iters"])); running tmcmc_long")
    end
    for r in 1:REPEATS
        for (name, burn, thin, store) in (("tmcmc_long", 20, 3, longs), ("tmcmc_prod", cfg.tmcmc_burnin, cfg.tmcmc_thin, prods))
            name == "tmcmc_long" && (SKIP_LONG || ref_idx !== nothing) && continue
            SUBSET && (name == "tmcmc_long" ? error("DIAG_SUBSET=1: iteration $k is not in the saved long reference (iterations $(LONG_REF["iters"]))") : continue)   # tmcmc_prod is reused below
            Random.seed!(10_000 * k + 100 * r + (name == "tmcmc_long" ? 1 : 2))   # ST-MCMC's MH moves use the global RNG
            dg = Dict{String, Any}()
            t0 = time()
            push!(store, offline_tmcmc(prob, gps, NPART, MersenneTwister(1000 * k + r + (name == "tmcmc_long" ? 0 : 500)); burnin = burn, thin = thin, beta2 = name == "tmcmc_prod" ? BETA2 : 0.01, diag = dg))
            secs[name][ik] = (isnan(secs[name][ik]) ? 0.0 : secs[name][ik]) + (time() - t0) / REPEATS
            logev[name][r, ik] = dg["tmcmc_log_ev"]
            if name == "tmcmc_prod"
                accept[r, ik] = get(dg, "tmcmc_accept", NaN); stages[r, ik] = get(dg, "tmcmc_stages", NaN)
            end
        end
    end
    if SUBSET   # reused draws (saved_samples holds the pooled production runs, NPART columns each, and the run's iekf_prod ensemble)
        E = REUSE["saved_samples"][k]["samples"]
        Float64(REUSE["npart"]) == NPART || println("  note: reused tmcmc_prod runs have $(REUSE["npart"]) particles, this test uses NPART=$NPART")
        push!(prods, Matrix{Float64}(E["tmcmc_prod"][:, 1:min(REUSE["npart"], end)]))   # run 1 only
        println("  reused from $(basename(REUSE_PATH)): tmcmc_prod run 1 ($(size(prods[1], 2)) draws), iekf_prod ($(size(E["iekf_prod"], 2)) draws)")
    end
    Xref = reduce(hcat, SKIP_LONG ? prods : longs)
    μref, sref = vec(mean(Xref; dims = 2)), spreadof(Xref)
    refruns = SKIP_LONG ? prods : longs
    floor_energy[ik] = REPEATS >= 2 ? energy_distance(refruns[1], refruns[2]) : NaN
    floor_energy_small[ik] = REPEATS >= 2 ? energy_distance(thincols(refruns[1], NPART_EKP), refruns[2]) : NaN

    Random.seed!(10_000 * k + 7)
    t0 = time()
    EKI_ONLY || SUBSET || (novar = run_tmcmc_novar(prob, gps, NPART, MersenneTwister(1000 * k + 700); burnin = cfg.tmcmc_burnin, thin = cfg.tmcmc_thin))
    EKI_ONLY || SUBSET || (secs["tmcmc_novar"][ik] = time() - t0)
    iekfs = Dict{String, Matrix{Float64}}()
    for (name, iters, step) in iekf_runs
        t0 = time()
        iekfs[name] = run_iekf(prob, gps, NPART_EKP, MersenneTwister(1000 * k + 900); step = step, iters = iters)
        secs[name][ik] = time() - t0
    end
    for (name, T, proc, gpn) in dmc_runs
        t0 = time()
        if proc === :eks_prod   # production EKS: cfg.eks_n_particles members, eks_alpha, eks_max_iters steps; thinned to NPART_EKP draws below so it is scored like the others
            dg = Dict{String, Any}()
            iekfs[name] = run_eks(prob, gps, cfg.eks_n_particles, MersenneTwister(1000 * k + 900); T_end = cfg.eks_T, max_iters = cfg.eks_max_iters, sampler_type = cfg.eks_sampler_type, alpha = cfg.eks_alpha, diag = dg)
            secs[name][ik] = time() - t0
            dmc_info[name][:, ik] = [dg["eks_steps"], dg["eks_T_reached"]]
            continue
        end
        iekfs[name], nst, Treached, _ = proc === :sampler ? run_sampler_stable(prob, gps, NPART_EKP, MersenneTwister(1000 * k + 900); T_end = T, max_iters = SAMPLER_MAXIT, sampler_type = SAMPLER_TYPE) :
                                        run_iekf_dmc(prob, gps, NPART_EKP, MersenneTwister(1000 * k + 900); terminate_at = T, max_iters = DMC_MAXIT, process = proc, gp_noise = gpn)
        secs[name][ik] = time() - t0
        dmc_info[name][:, ik] = [nst, Treached]
    end
    samples = Dict("saved" => saved_posterior(D, k), "tmcmc_prod" => reduce(hcat, prods), iekfs...)
    EKI_ONLY || SUBSET || (samples["tmcmc_novar"] = novar)
    SKIP_LONG || (samples["tmcmc_long"] = Xref)
    if SUBSET   # every scored method on NPART_EKP draws
        samples["iekf_prod"] = Matrix{Float64}(REUSE["saved_samples"][k]["samples"]["iekf_prod"])
        samples["tmcmc_prod"] = thincols(prods[1], NPART_EKP)
        samples["tmcmc_long"] = thincols(refruns[1], NPART_EKP)
        EKS_PROD && (samples["eks_prod"] = thincols(samples["eks_prod"], NPART_EKP))
        for name in sampler_names; size(samples[name], 2) == NPART_EKP || @warn "$name has $(size(samples[name], 2)) draws, not NPART_EKP = $NPART_EKP"; end
    end
    for (is, name) in enumerate(sampler_names)
        X = samples[name]
        res["dmean"][is, ik] = norm(vec(mean(X; dims = 2)) .- μref) / (sqrt(k_in) * sref)
        res["sratio"][is, ik] = spreadof(X) / sref
        # the reference sampler is scored as run 1 against the pool of the OTHER runs (against a pool containing itself it would be biased low)
        res["energy"][is, ik] = name == REFNAME && REPEATS >= 2 ? energy_distance(SUBSET ? X : refruns[1], reduce(hcat, refruns[2:end])) : energy_distance(X, Xref)
    end
    if HAS_FORCING   # the same three scores on the implied forcing (RMS units: distances divided by sqrt(nF)); the reference is scored as above
        Fruns = [forcing_curves(prob, S.cell, r) for r in refruns]
        Fref = reduce(hcat, Fruns); fs = 1 / sqrt(size(Fref, 1))
        μFref, sFref = vec(mean(Fref; dims = 2)), spreadof(Fref)
        floor_energy_f[ik] = REPEATS >= 2 ? fs * energy_distance(Fruns[1], Fruns[2]) : NaN
        floor_energy_f_small[ik] = REPEATS >= 2 ? fs * energy_distance(thincols(Fruns[1], NPART_EKP), Fruns[2]) : NaN
        for (is, name) in enumerate(sampler_names)
            F = forcing_curves(prob, S.cell, samples[name])
            res["fdmean"][is, ik] = fs * norm(vec(mean(F; dims = 2)) .- μFref)
            res["fsratio"][is, ik] = spreadof(F) / sFref
            res["fenergy"][is, ik] = name == REFNAME && REPEATS >= 2 ? fs * energy_distance(SUBSET ? F : Fruns[1], reduce(hcat, Fruns[2:end])) : fs * energy_distance(F, Fref)
        end
    end
    saved_samples[k] = Dict{String, Any}("samples" => Dict(name => subcols(samples[name]) for name in sampler_names if name != REFNAME), "reference_runs" => [subcols(r) for r in refruns], "ref" => REFNAME)
    println(rpad("  sampler", 26), rpad("dmean", 10), rpad("sratio", 10), rpad("energy", 10), HAS_FORCING ? rpad("F dmean", 10) * rpad("F sratio", 10) * rpad("F energy", 10) : "", "secs")
    for (is, name) in enumerate(sampler_names)
        println("  ", rpad(name, 24), rpad(round(res["dmean"][is, ik]; sigdigits = 3), 10), rpad(round(res["sratio"][is, ik]; sigdigits = 3), 10),
                rpad(round(res["energy"][is, ik]; sigdigits = 3), 10),
                HAS_FORCING ? rpad(round(res["fdmean"][is, ik]; sigdigits = 3), 10) * rpad(round(res["fsratio"][is, ik]; sigdigits = 3), 10) * rpad(round(res["fenergy"][is, ik]; sigdigits = 3), 10) : "", round(get(secs, name, [NaN])[ik]; sigdigits = 3))
    end
    println("  MC noise floor (energy distance between two independent $(REFNAME) runs): ", round(floor_energy[ik]; sigdigits = 3), "   (with $NPART_EKP draws on one side, the floor for the EKP samplers: $(round(floor_energy_small[ik]; sigdigits = 3)))", HAS_FORCING ? "   (forcing space, RMS units: $(round(floor_energy_f[ik]; sigdigits = 3)))" : "")
    println("  log-evidence  tmcmc_prod: ", round.(logev["tmcmc_prod"][:, ik]; sigdigits = 5), SKIP_LONG ? "" : "   tmcmc_long: $(round.(logev["tmcmc_long"][:, ik]; sigdigits = 5))")
    println("  tmcmc_prod stages: ", stages[:, ik], "  mean MH acceptance: ", round.(accept[:, ik]; sigdigits = 3))
    for name in dmc_names
        println("  $name: ", Int(dmc_info[name][1, ik]), " steps, reached T = ", round(dmc_info[name][2, ik]; sigdigits = 4), dmc_info[name][1, ik] >= (occursin("_stable_", name) || name == "eks_prod" ? SAMPLER_MAXIT : DMC_MAXIT) ? "  (iteration cap hit)" : "")
    end
end

tag = "$(method_key)_$(case_stem(OFFLINE_CASE))_N$(S.N_ens)_seed$(S.seed)_$(cfg.calibrate_date)$(SUBSET ? (EKS_PROD ? "_subset_eksprod" : "_subset") : EKI_ONLY ? (LONG ? "_ekilong" : "_ekionly") : SKIP_LONG ? "_nolong" : "")$(isempty(GPN_TS) ? "" : "_gpnoise")$(BETA2 == 0.01 ? "" : "_beta2$(BETA2)")"
JLD2.save(joinpath(OFFLINE_OUT, "test2_$(tag).jld2"), "results", res, "floor_energy_forcing", floor_energy_f, "floor_energy_small", floor_energy_small, "floor_energy_forcing_small", floor_energy_f_small, "npart_ekp", NPART_EKP, "saved_samples", saved_samples, "samplers", sampler_names, "iters", ITERS, "floor_energy", floor_energy, "logev", logev, "secs", secs,
          "npart", NPART, "repeats", REPEATS, "ref", REFNAME, "long_ref_file", LONG_REF === nothing ? "" : LONG_REF_PATH, "long_ref_iters", LONG_REF === nothing ? Int[] : LONG_REF["iters"], "beta2", BETA2, "accept", accept, "stages", stages, "dmc_T", DMC_TS, "eki_T", EKI_TS, "dmc_info", dmc_info, "tmcmc_impl", String(TMCMC_IMPL), "N_ens", S.N_ens, "seed", S.seed, "variant", String(cfg.variant), "case", String(OFFLINE_CASE))
cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a63d2"]
panels = []
PANEL_SPECS = [("energy", "energy distance to reference (dotted: MC floor)", :log10, nothing), ("dmean", "mean shift / reference spread", :log10, nothing), ("sratio", "spread / reference spread", :identity, 1.0)]
HAS_FORCING && append!(PANEL_SPECS, [("fenergy", "FORCING space: energy distance, RMS units (dotted: floor)", :log10, nothing), ("fdmean", "FORCING space: RMS mean shift", :log10, nothing), ("fsratio", "FORCING space: spread / reference spread", :identity, 1.0)])
for (m, ttl, ysc, ref) in PANEL_SPECS
    p = plot(; title = ttl, titlefontsize = 9, yscale = ysc, xticks = (1:length(sampler_names), sampler_names), xrotation = 30, legend = m in ("energy", "fenergy") ? :topleft : false, bottom_margin = 8Plots.mm)
    for (ik, k) in enumerate(ITERS)
        scatter!(p, 1:length(sampler_names), max.(res[m][:, ik], 1e-6); label = "k=$k", color = cols[mod1(ik, length(cols))], ms = 6)
        m == "energy" && hline!(p, [floor_energy[ik]]; color = cols[mod1(ik, length(cols))], ls = :dot, label = false)
        m == "energy" && hline!(p, [floor_energy_small[ik]]; color = cols[mod1(ik, length(cols))], ls = :dash, label = false)
        m == "fenergy" && hline!(p, [floor_energy_f[ik]]; color = cols[mod1(ik, length(cols))], ls = :dot, label = false)
        m == "fenergy" && hline!(p, [floor_energy_f_small[ik]]; color = cols[mod1(ik, length(cols))], ls = :dash, label = false)
    end
    ref === nothing || hline!(p, [ref]; color = :gray, ls = :dash, label = false)
    push!(panels, p)
end
fig = plot(panels...; layout = (HAS_FORCING ? 2 : 1, 3), size = (1500, HAS_FORCING ? 960 : 480), plot_title = "test2: sampler convergence on a frozen GP — $(method_key) $(OFFLINE_CASE) N_ens=$(S.N_ens) seed=$(S.seed)", plot_titlefontsize = 10, dpi = 130)
savefig(fig, joinpath(OFFLINE_OUT, "test2_$(tag).png"))
println("\nSaved ", joinpath(OFFLINE_OUT, "test2_$(tag).{jld2,png}"))

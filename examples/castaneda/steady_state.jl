###############################################################
# Castañeda steady state — backward VFI + demographics forward #
###############################################################
#
# Two pieces:
#
#   (1) Backward VFI on the BLOCK (`model.jl`). The block's `MarkovStage(:age)`
#       carries a sub-stochastic matrix whose oldest row is zero — a built-in
#       terminal condition (no continuation after certain death) — so the
#       Bellman backward iteration is a contraction and `solve_vfi_…!` runs
#       to a fixed point unchanged.
#
#   (2) THE DEMOGRAPHICS OUTER LOOP (this file). The block's chain ends in an
#       `EntryStage` reading `env.newborn`; its `MarkovStage(:age)` bleeds the
#       deceased off the age axis, and its `bequest_w` `at_start` moment reports
#       the deceased's wealth marginal. That marginal becomes the next newborn
#       inflow — at age 1, carrying the deceased's wealth as ACCIDENTAL BEQUESTS,
#       with earnings drawn from the ergodic earnings distribution. The inflow
#       depends on the distribution it helps determine, so the driver iterates on
#       it: `solve_lambda_steady_state_given_env!` at the current inflow, the
#       bequest moment at the solved distribution, then the next inflow. One death
#       funds one newborn, so the stationary population carries unit mass.

include("model.jl")

using Printf

"""
Solve the Castañeda steady state: backward VFI on the block, then an outer loop on the
newborn inflow that closes the demographics.

The block's `EntryStage` reads the newborn inflow `env.newborn`; the age Markov bleeds
the deceased off the age axis and its `bequest_w` moment reports the wealth marginal of
that mass. The driver iterates to the fixed point: `solve_lambda_steady_state_given_env!`
at the current inflow, the bequest moment at the solved Λ, the next inflow built from it
— renormalizing Λ to unit mass each pass. At the fixed point one death funds one newborn:
the inflow equals the deceased mass and ΣΛ = 1.
"""
function castaneda_steady_state(p = castaneda_params;
                                tol = 1e-10, max_iter = 50_000, verbosity = 1)
    hh       = castaneda_household(p)
    base_env = castaneda_env(p)
    nw, ne, na = p.N_w, length(p.e_grid), p.N_age
    π0       = earnings_stationary(p)

    # Newborn inflow guess: unit mass at age 1, zero wealth, ergodic earnings.
    newborn = zeros(nw, ne, na)
    newborn[1, :, 1] .= π0
    env = merge(base_env, (; newborn))

    # (1) Backward VFI — terminal condition baked into the age matrix's zero row. The
    # entry stage is the identity on V, so the value recursion is unchanged.
    vfi = solve_vfi_steady_state_given_env!(hh, env)

    # (2) Demographics outer loop on the newborn inflow. The inner solve is the chain's
    # stationary Λ at the current `env.newborn`; the block's `bequest_w` moment at that Λ
    # gives the next inflow, and the loop closes when the inflow stops moving.
    diff, iters, Λ = Inf, 0, nothing
    while diff > tol
        lam = solve_lambda_steady_state_given_env!(hh; Λ_init = Λ, tol)
        Λ   = lam.Λ ./ sum(lam.Λ)            # unit stationary population
        compute_moments!(hh, Λ, env)         # pair the bequest moment with this distribution
        beq = moments(hh).bequest_w          # wealth marginal of the deceased
        newborn_new = zeros(nw, ne, na)
        @views newborn_new[:, :, 1] .= beq * π0'  # newborns carry the deceased's wealth as bequests
        diff    = maximum(abs, newborn_new .- newborn)
        newborn = newborn_new
        env     = merge(base_env, (; newborn))
        backward!(hh, vfi.V, env)            # reseat the entry inflow for the next pass
        iters  += 1
        iters == max_iter && error("castaneda demographics loop failed to converge (diff = $diff)")
    end

    # The final pairing reads K_supplied at the block's start boundary against the stationary
    # Λ — the unit-mass population the block acts on, newborn inflow included.
    compute_moments!(hh, Λ, env)
    K = moments(hh).K_supplied

    # Diagnostics: the block's age moments, paired with the same stationary Λ.
    m          = moments(hh)
    age_mass   = m.age_mass
    age_wealth = [age_mass[a] > 0 ? m.age_wealth_sum[a] / age_mass[a] : 0.0 for a in 1:na]

    if verbosity > 0
        @printf "Castañeda steady state (β=%.2f σ=%.1f r=%.3f, N_age=%d, retire=%d, surv_ret=%.2f)\n" p.β p.σ p.r p.N_age p.retire_age p.surv_ret
        @printf "  ΣΛ (total mass)        : %.8f\n" sum(Λ)
        @printf "  V finite               : %s  (VFI iters %d)\n" all(isfinite, vfi.V) vfi.iters
        @printf "  demographics iters     : %d  (final diff %.2e)\n" iters diff
        @printf "  aggregate wealth K     : %.4f\n" K
        @printf "  retired population share: %.4f\n" sum(age_mass[p.retire_age:end])
        @printf "  age population shares  : %s\n" join((@sprintf("%.3f", m) for m in age_mass), " ")
        @printf "  mean wealth by age     : %s\n" join((@sprintf("%.2f", x) for x in age_wealth), " ")
    end

    return (; V = vfi.V, Λ, K, age_mass, age_wealth, demo_iters = iters)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving Castañeda OLG steady state…")
    @time castaneda_steady_state()
end

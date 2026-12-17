###############################################################
# Life-cycle solve — age as a state, stationary solve           #
###############################################################

# A finite-horizon life cycle is the stationary solution of a block carrying age
# as a state: `AdvanceAgeStage` ages every household and `EntryStage` replaces
# the cohort that leaves at the top with newborns, so the block's stationary `V`
# is the backward induction and its `Λ` is the cohort cross-section (one unit
# cohort at each age). The household block itself (`model.jl`) is a `∘`-chain of
# existing stages with no bespoke stage.

include("model.jl")

using Printf

"""
Solve the finite-horizon life-cycle household with the exported stationary solver.
The block's age state threads each age's continuation value into the previous
age (`V`), and its newborn entry reproduces the forward cohort: `Λ[:, :, a]` is
the age-a distribution of a unit cohort, so each age-slice carries mass 1 and the
block's `mean_wealth` is the age profile; their average over the `N` living ages
is the cross-sectional mean.

Returns the stacked `V`/`Λ` tensors, the per-age mean-wealth profile, the
cross-sectional `mean_wealth`, and the seated per-age savings policies.
"""
function life_cycle_solve(p = life_cycle_params; verbosity = 1)
    hh = life_cycle_household(p)
    N  = p.N

    res = solve_steady_state_given_env!(hh, (; r = p.r); Λ_init = newborn_distribution(p))

    V_stack = res.V
    Λ_stack = res.Λ
    age_mean_wealth  = res.moments.mean_wealth   # length N; each age-slice has unit mass
    mean_wealth_xsec = sum(age_mean_wealth) / N
    saving_policies = [res.policies.b_next[:, :, a:a] for a in 1:N]

    if verbosity > 0
        @printf "Life-cycle solve (N = %d, σ = %.1f, r = %.3f, β = %.3f)\n" N p.σ p.r p.β
        @printf "  per-age cohort mass     : min %.6f, max %.6f (target 1.0)\n" minimum(sum(Λ_stack; dims = (1, 2))) maximum(sum(Λ_stack; dims = (1, 2)))
        @printf "  V finite                : %s\n" all(isfinite, V_stack)
        @printf "  mean wealth (x-section) : %.4f\n" mean_wealth_xsec
        @printf "  wealth at age 1 / peak  : %.4f / %.4f (peak at age %d)\n" age_mean_wealth[1] maximum(age_mean_wealth) argmax(age_mean_wealth)
        @printf "  wealth at final age %d   : %.4f\n" N age_mean_wealth[N]
    end

    return (; V = V_stack, Λ = Λ_stack,
              mean_wealth = mean_wealth_xsec,
              age_mean_wealth,
              policies = saving_policies)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving finite-horizon life-cycle household…")
    @time life_cycle_solve()
end

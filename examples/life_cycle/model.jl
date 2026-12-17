###############################################################
# Life-cycle / OLG consumption-savings — finite horizon        #
###############################################################

# A finite-horizon life-cycle household (Gourinchas–Parker 2002;
# Cocco–Gomes–Maenhout 2005). The household block is **one existing chain**
# carrying age as a state:
#
#     IncomeShock ∘ Receipt ∘ ConsumptionSavings ∘ AdvanceAgeStage ∘ EntryStage
#
#   IncomeShock — `MarkovStage` on the income axis (persistent earnings risk).
#   Receipt     — `WealthChangeStage` `b ↦ (1+r)·b + y(age)·ε` (cash-on-hand,
#                 deterministic hump-shaped age earnings `y(age)` times the
#                 transitory/persistent income state `ε`).
#   ConsumptionSavings — `ConsumptionSavingsStage` picks next-period wealth
#                 `b'` on the wealth grid; `c = x − b'`.
#   AdvanceAgeStage — moves every household up one age level; the oldest cohort
#                 leaves the population (no survival risk: every household lives
#                 the full horizon).
#   EntryStage  — injects each period's newborn cohort at age 1: zero wealth, the
#                 ergodic income draw, mass one.
#
# The block's stationary distribution is the life-cycle cross-section: one unit
# cohort at each age, aged by `AdvanceAgeStage` and replaced at the bottom by
# `EntryStage`. `solve_steady_state_given_env!` therefore solves the whole
# finite-horizon household: `V` is the backward induction (death at the top ends
# the recursion) and `Λ` is the cohort cross-section.
#
# **No bespoke household stage is rolled here** — the block is a `∘`-chain of
# existing stages. Returns and the age-earnings profile are exogenous (partial
# equilibrium, the standard GP/CGM setup): there is no market to clear.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct LifeCycleParams
    β :: Float64       = 0.96
    σ :: Float64       = 2.0                       # CRRA
    r :: Float64       = 0.03                      # exogenous gross-of-depreciation real rate
    N :: Int           = 30                        # number of life-cycle periods (ages)
    # Persistent income state (CGM-style 3-state Markov on log earnings).
    ε_grid :: Vector{Float64} = [0.7, 1.0, 1.3]
    P_ε    :: Matrix{Float64} = [0.8 0.15 0.05;
                                 0.1 0.80 0.10;
                                 0.05 0.15 0.80]
    # Hump-shaped deterministic age-earnings (Gourinchas–Parker): a quadratic
    # in age peaking at `peak_age`, scaled to `y_peak`, with a retirement
    # replacement `repl` after `retire_age`.
    peak_age   :: Int     = 18
    retire_age :: Int     = 24
    y_peak     :: Float64 = 1.0
    y_curv     :: Float64 = 0.45                    # depth of the hump at the endpoints
    repl       :: Float64 = 0.5                     # retirement replacement of peak earnings
    N_w   :: Int       = 120
    w_min :: Float64   = 0.0
    w_max :: Float64   = 60.0
end

Base.Broadcast.broadcastable(p::LifeCycleParams) = Ref(p)

const life_cycle_params = LifeCycleParams()


# Earnings profile and the ergodic newborn income distribution #
#-------------------------------------------------------------#

"""
Deterministic age-earnings `y(age)` (Gourinchas–Parker hump): a downward
quadratic in age peaking at `p.peak_age`, normalised to `p.y_peak` at the
peak and dropping to `p.y_peak·(1−p.y_curv)` at the life endpoints; after
`p.retire_age` earnings are the flat retirement replacement `p.repl·p.y_peak`.
"""
function age_earnings(age::Integer, p = life_cycle_params)
    age > p.retire_age && return p.repl * p.y_peak
    span = max(p.peak_age - 1, p.N - p.peak_age)        # half-width to the farther endpoint
    drop = p.y_curv * ((age - p.peak_age) / span)^2
    return p.y_peak * (1 - drop)
end

"""
Stationary distribution of the income Markov chain `p.P_ε` — the newborn draw
over the persistent income state. Power-iterates the row-stochastic transpose.
"""
function income_stationary(p = life_cycle_params)
    n = length(p.ε_grid)
    π = fill(1 / n, n)
    for _ in 1:10_000
        π_next = p.P_ε' * π
        maximum(abs, π_next - π) < 1e-14 && (π = π_next; break)
        π = π_next
    end
    return π ./ sum(π)
end


# Household chain assembly #
#--------------------------#

"""
The newborn cohort's start-of-period law at age 1: zero wealth (the first wealth
grid point), the ergodic income draw `income_stationary(p)`, and mass one. Every
other age is empty — the newborn enters through `EntryStage` and is aged by
`AdvanceAgeStage`.
"""
function newborn_distribution(p = life_cycle_params)
    g = zeros(p.N_w, length(p.ε_grid), p.N)
    g[1, :, 1] .= income_stationary(p)
    return g
end

"""
The life-cycle household block: `IncomeShock ∘ Receipt ∘ ConsumptionSavings ∘
AdvanceAgeStage ∘ EntryStage` over the `(wealth, income, age)` layout, with
`mean_wealth`, the mean wealth of the cohort entering each age, kept `by = :age`.
`AdvanceAgeStage` ages every household and drops the oldest cohort; `EntryStage`
injects the newborn cohort at age 1 with `newborn_distribution`. The stationary
distribution is the life-cycle cross-section.
"""
function life_cycle_household(p = life_cycle_params)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(p.w_min, p.w_max, p.N_w; spacing = :log),
        :income => Discrete(p.ε_grid),
        :age    => Discrete(collect(1:p.N)),
    )

    shock   = MarkovStage(layout; axis = :income, transition_matrix = p.P_ε')
    receipt = WealthChangeStage(layout;
        wealth_post = (; wealth, income, age, env) -> (1 + env.r) * wealth + age_earnings(age, p) * income) # defaults: (; axis = :wealth)
    savings = with_moments(ConsumptionSavingsStage(layout;
        β       = p.β,
        utility = (; c) -> u_crra(c, Val(p.σ)),
    ); b_next = policy((; wealth_next) -> wealth_next)) # defaults: (; axis = :wealth, skip_monotonicity_check = false)

    aging = AdvanceAgeStage(layout; absorb_top = false)
    entry = EntryStage(layout; entry = newborn_distribution(p))

    return with_moments(shock ∘ receipt ∘ savings ∘ aging ∘ entry;
        mean_wealth = at_start(:wealth; by = :age))
end

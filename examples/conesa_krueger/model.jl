###############################################################
# Conesa–Krueger (1999) — OLG with PAYG social security        #
###############################################################

# Conesa & Krueger (1999), "Social Security Reform with Heterogeneous
# Agents", in its steady-state, partial-equilibrium form. The household is
# the life_cycle household PLUS an unfunded pay-as-you-go (PAYG) social
# security system: working-age agents pay a flat payroll tax `τ` on labor
# earnings; retirees (age > `retire_age`) draw a flat benefit `b`. With
# each cohort carrying unit mass, the unfunded PAYG balance is
#
#     b · (#retired cohorts) = τ · (aggregate labor earnings).
#
# The household block carries the age structure as a full `:age` axis and has
# **no bespoke household stage** — the social security tax/benefit rides the
# receipt `WealthChangeStage` closure, which reads the agent's age:
#
#     IncomeShock ∘ Receipt+SS ∘ ConsumptionSavings ∘ AdvanceAgeStage ∘ EntryStage
#
#   IncomeShock  — `MarkovStage` on the income axis (persistent earnings risk).
#   Receipt+SS   — `WealthChangeStage` `b ↦ (1+r)·b + (1−τ)·y(age)·ε + benefit(age)`.
#                  A worker pays the payroll tax `τ` on labor earnings
#                  `y(age)·ε` and draws no benefit; a retiree has no labor
#                  earnings (`y=0`) and draws the flat benefit `b`.
#   ConsumptionSavings — `ConsumptionSavingsStage` picks next-period wealth
#                  `b'` on the wealth grid; `c = x − b'`.
#   AdvanceAgeStage — moves every household up one age level; the oldest
#                  cohort leaves the population (no survival risk: every
#                  household lives the full horizon).
#   EntryStage   — injects each period's newborn cohort at age 1: zero wealth,
#                  the ergodic income draw, mass one.
#
# The stationary distribution of the block is the life-cycle cross-section:
# one unit cohort at each age, aged by `AdvanceAgeStage` and replaced at the
# bottom by `EntryStage`. `solve_steady_state_given_env!` therefore solves the
# whole OLG household: `V` is the finite-horizon backward induction (death at
# the top ends the recursion) and `Λ` is the cohort cross-section. On top of
# the block the unfunded system must balance, a plain outer loop on the
# benefit `b` (the same status as a tatonnement on K̄). Prices `r`, `w` and the
# earnings profile are exogenous (partial equilibrium).

using HouseholdStages


# Parameters #
#------------#

@kwdef struct ConesaKruegerParams
    β :: Float64       = 0.96
    σ :: Float64       = 2.0                        # CRRA
    r :: Float64       = 0.04                       # exogenous real rate
    N :: Int           = 24                         # number of life-cycle periods (ages)
    retire_age :: Int  = 16                         # work for ages 1…retire_age; retired after
    τ :: Float64       = 0.10                       # PAYG payroll tax on labor earnings
    # Persistent income state (3-state Markov on idiosyncratic earnings).
    ε_grid :: Vector{Float64} = [0.7, 1.0, 1.3]
    P_ε    :: Matrix{Float64} = [0.8 0.15 0.05;
                                 0.1 0.80 0.10;
                                 0.05 0.15 0.80]
    # Hump-shaped deterministic age-earnings (peaks at `peak_age`), zero after
    # retirement (retirees live purely off the SS benefit + their savings).
    peak_age :: Int     = 12
    y_peak   :: Float64 = 1.0
    y_curv   :: Float64 = 0.45                       # depth of the hump at the working-life endpoints
    N_w   :: Int       = 100
    w_min :: Float64   = 0.0
    w_max :: Float64   = 40.0
end

Base.Broadcast.broadcastable(p::ConesaKruegerParams) = Ref(p)

const conesa_krueger_params = ConesaKruegerParams()


# Earnings profile and the ergodic newborn income distribution #
#-------------------------------------------------------------#

"""
Deterministic age-earnings `y(age)` for a worker (Conesa–Krueger hump): a
downward quadratic in age over the working life, normalised to `p.y_peak` at
`p.peak_age` and dropping to `p.y_peak·(1−p.y_curv)` at the working-life
endpoints. Retirees (`age > p.retire_age`) have NO labor earnings — they live
off the social-security benefit and their savings — so this returns `0`.
"""
function age_earnings(age::Integer, p = conesa_krueger_params)
    age > p.retire_age && return 0.0
    span = max(p.peak_age - 1, p.retire_age - p.peak_age)   # half-width to the farther work endpoint
    drop = p.y_curv * ((age - p.peak_age) / span)^2
    return p.y_peak * (1 - drop)
end

"""
Stationary distribution of the income Markov chain `p.P_ε` — the newborn draw
over the persistent income state. Power-iterates the row-stochastic transpose.
"""
function income_stationary(p = conesa_krueger_params)
    n = length(p.ε_grid)
    π = fill(1 / n, n)
    for _ in 1:10_000
        π_next = p.P_ε' * π
        maximum(abs, π_next - π) < 1e-14 && (π = π_next; break)
        π = π_next
    end
    return π ./ sum(π)
end

"""
The newborn cohort's start-of-period law at age 1: zero wealth (the first
wealth-grid point), the ergodic income draw `income_stationary(p)`, and mass
one. Every other age is empty — the newborn enters through `EntryStage` and is
aged by `AdvanceAgeStage`.
"""
function newborn_distribution(p = conesa_krueger_params)
    g = zeros(p.N_w, length(p.ε_grid), p.N)
    g[1, :, 1] .= income_stationary(p)
    return g
end


# Household chain assembly #
#--------------------------#

"""
The Conesa–Krueger OLG household block: `IncomeShock ∘ Receipt+SS ∘
ConsumptionSavings ∘ AdvanceAgeStage ∘ EntryStage` over the `(wealth, income,
age)` layout. `AdvanceAgeStage` ages every household and drops the oldest
cohort; `EntryStage` injects the newborn cohort at age 1 with
`newborn_distribution`. The stationary distribution is the life-cycle
cross-section. Moments: mean wealth and mean productivity by age, each paired
with the cohort entering its age; the savings policy is tabulated on its start
layout as `b_next`.
"""
function conesa_krueger_household(p = conesa_krueger_params)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(p.w_min, p.w_max, p.N_w; spacing = :log),
        :income => Discrete(p.ε_grid),
        :age    => Discrete(collect(1:p.N)),
    )

    shock   = MarkovStage(layout; axis = :income, transition_matrix = p.P_ε')
    # Receipt with the PAYG social-security wedge: a worker earns the post-tax
    # wage `(1−τ)·y(age)·ε` and draws no benefit; a retiree has no labor
    # earnings and draws the flat benefit `env.benefit`.
    receipt = WealthChangeStage(layout;
        wealth_post = (; wealth, income, age, env) ->
            (1 + env.r) * wealth +
            (age > p.retire_age ? env.benefit : (1 - p.τ) * age_earnings(age, p) * income))
    # defaults: (; axis = :wealth, skip_monotonicity_check = false)
    savings = ConsumptionSavingsStage(layout;
        β       = p.β,
        utility = (; c) -> u_crra(c, Val(p.σ)))
    savings = with_moments(savings; b_next = policy((; wealth_next) -> wealth_next))
    aging   = AdvanceAgeStage(layout; absorb_top = false)
    entry   = EntryStage(layout; entry = newborn_distribution(p))

    return with_moments(shock ∘ receipt ∘ savings ∘ aging ∘ entry;
        mean_wealth       = at_start(:wealth; by = :age),
        mean_productivity = at_start(:income; by = :age))
end

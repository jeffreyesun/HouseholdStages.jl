####################################################################################
# Prescott, Rogerson and Wallenius (2009) — life-cycle hours with nonlinear earnings #
####################################################################################

# A worker lives `N` periods. Each period it chooses hours from a few levels and saves. Earnings
# are w·e(age)·max(h − h̄, 0): the first h̄ hours of any workweek earn nothing, so earnings rise more
# than proportionally with hours and the worker either works a long week or not at all. Efficiency
# e(age) rises and then falls with age; once it has fallen far enough the worker stops working at
# once, and lives off its savings.
#
#   ChooseHours ∘ Budget ∘ ConsumptionSavings ∘ AdvanceAge ∘ Entry
#
# The ages sit on an `:age` axis: `AdvanceAgeStage` moves every cohort up one age and drops the
# oldest, and `EntryStage` adds a cohort of newborns with no wealth, so the steady state is the
# stationary cross-section of all ages, of mass one. The return is exogenous (partial equilibrium).

using HouseholdStages


# Parameters #
#------------#

@kwdef struct PRWParams
    β      :: Float64 = 0.96
    r      :: Float64 = 0.04                       # return per period, β(1 + r) ≈ 1
    w      :: Float64 = 1.0
    α      :: Float64 = 1.5                        # weight on leisure, α·log(1 − h)
    h̄      :: Float64 = 0.15                       # hours that earn nothing: the nonlinearity
    hours  :: Vector{Float64} = [0.0, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]
    N      :: Int     = 25                         # periods of two years, ages 20–68
    e_slope :: Float64 = 0.10                      # efficiency e(a) = exp(e_slope·x − e_curve·x²), x = a − 1
    e_curve :: Float64 = 0.005
    N_w    :: Int     = 60
    w_max  :: Float64 = 15.0
end

Base.Broadcast.broadcastable(p::PRWParams) = Ref(p)

const prw_params = PRWParams()


# Earnings and preferences #
#--------------------------#

"Efficiency at age index `a`: hump-shaped, peaking at `1 + e_slope/(2e_curve)`."
efficiency(a, p) = exp(p.e_slope * (a - 1) - p.e_curve * (a - 1)^2)

"Earnings at hours `h` and age `a`: the first `h̄` hours of the week earn nothing."
earnings(h, a, p) = p.w * efficiency(a, p) * max(h - p.h̄, 0.0)

"Utility of leisure at hours `h`, the work reward of the hours choice."
leisure(h, p) = p.α * log(1 - h)


# Household block #
#-----------------#

"""
The life-cycle household block. `ChooseHours` carries the moments by age: mass, total hours and the
mass working; and the mass at each hours level.
"""
function prw_household(p = prw_params)
    n_h    = length(p.hours)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :age    => Discrete(collect(1:p.N)),
        :hours  => Discrete(p.hours),
    )
    newborns = zeros(p.N_w, p.N, n_h)
    newborns[1, 1, 1] = 1 / p.N                                          # one cohort a period, no wealth

    choose  = with_moments(
        ArgmaxStage(layout; axis = :hours,
            reward = repeat([leisure(h, p) for h in p.hours], 1, n_h));   # same reward from every origin
        mass_by_age    = at_end(1.0; by = :age),
        hours_by_age   = at_end(:hours; by = :age),
        workers_by_age = at_end((; hours) -> Float64(hours > 0); by = :age),
        mass_by_hours  = at_end(1.0; by = :hours))
    budget  = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, age, hours, env) -> (1 + env.r) * wealth + earnings(hours, age, p))
    savings = ConsumptionSavingsStage(layout; β = p.β, axis = :wealth, utility = (; c) -> log(c))
    age_up  = AdvanceAgeStage(layout; axis = :age, absorb_top = false)
    entry   = EntryStage(layout; entry = newborns)

    hh = choose ∘ budget ∘ savings ∘ age_up ∘ entry
    return moments_at_end(hh; mean_wealth = :wealth, mass = 1.0)
end

"Exogenous env: the return on savings."
prw_env(p = prw_params) = (; p.r)

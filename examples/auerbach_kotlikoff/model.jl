##################################################################
# Auerbach–Kotlikoff (1987) — deterministic overlapping generations #
##################################################################

# Each period a cohort of mass 1/N is born with no wealth, lives exactly N
# periods, works the first `N_work` of them on a hump-shaped efficiency
# profile, and lives on a pay-as-you-go pension afterwards. There is no income
# risk: the only motive to save is retirement. The stationary cross-section of
# all N cohorts is the steady state of one household block:
#
#     Receipt ∘ ConsumptionSavings ∘ Aging ∘ Birth
#
# Receipt            — `WealthChangeStage`, `a ↦ (1+r)·a + y(age)`: after-tax
#                      wage times efficiency while working, the pension after.
# ConsumptionSavings — `ConsumptionSavingsStage`, next-period wealth `a'`,
#                      `c = x − a'`, CRRA utility.
# Aging              — `AdvanceAgeStage` without `absorb_top`: every cohort
#                      moves up one age and the oldest leave, so the last
#                      age's continuation value is zero and it consumes all.
# Birth              — `EntryStage`, a newborn cohort of mass 1/N at zero
#                      wealth and age 1.
#
# Prices (r, w) and the pension come from the example's own tâtonnement on
# the capital–labor ratio in `steady_state.jl`.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct AKParams
    β      :: Float64 = 0.98
    σ      :: Float64 = 2.0          # CRRA (A–K use an IES of 0.25; 0.5 here)
    α      :: Float64 = 0.33         # capital share
    δ      :: Float64 = 0.08         # depreciation
    N      :: Int     = 55           # adult life, ages 21 … 75
    N_work :: Int     = 45           # working life, ages 21 … 65
    τ      :: Float64 = 0.10         # payroll tax financing the PAYG pension
    e_peak :: Float64 = 25.0         # age index at which efficiency peaks
    e_curv :: Float64 = 0.5          # depth of the efficiency hump at its endpoints
    N_w    :: Int     = 100
    w_max  :: Float64 = 30.0
end

Base.Broadcast.broadcastable(p::AKParams) = Ref(p)

const ak_params = AKParams()


# Demographics and efficiency #
#-----------------------------#

"Efficiency units of labor at `age`: a downward quadratic peaking at `p.e_peak`, zero after retirement."
function efficiency(age, p=ak_params)
    age > p.N_work && return 0.0
    span = max(p.e_peak - 1, p.N_work - p.e_peak)
    return 1 - p.e_curv * ((age - p.e_peak) / span)^2
end

"Aggregate efficiency labor: each cohort has mass 1/N."
labor_supply(p=ak_params) = sum(efficiency.(1:p.N, p)) / p.N

"The PAYG pension per retiree that balances the budget at wage `w`."
pension(w, p=ak_params) = p.τ * w * labor_supply(p) / ((p.N - p.N_work) / p.N)

"Non-asset income at `age`: after-tax earnings while working, the pension after."
nonasset_income(age, env, p=ak_params) =
    age <= p.N_work ? (1 - p.τ) * env.w * efficiency(age, p) : env.b


# Household block #
#-----------------#

"""
The Auerbach–Kotlikoff household block `Receipt ∘ ConsumptionSavings ∘ Aging ∘ Birth` on
`(wealth, age)`, with aggregate capital, population and the age profiles of assets (entering the
period) and consumption attached.
"""
function ak_household(p=ak_params)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :age    => Discrete(collect(1:p.N)),
    )
    newborns = zeros(p.N_w, p.N)
    newborns[1, 1] = 1 / p.N

    receipt = WealthChangeStage(layout; wealth_post = (; wealth, age, env) -> (1 + env.r) * wealth + nonasset_income(age, env, p))
    savings = with_moments(ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)));
                           C_by_age = at_start(consumption(); by = :age))
    aging   = AdvanceAgeStage(layout; absorb_top = false)
    birth   = EntryStage(layout; entry = newborns)

    return with_moments(receipt ∘ savings ∘ aging ∘ birth;
                        K = at_start(:wealth), pop = at_start(1.0), A_by_age = at_start(:wealth; by = :age))
end


# Prices #
#--------#

"Competitive prices and the balanced pension at capital–labor ratio `κ`."
function ak_prices(κ, p=ak_params)
    r = p.α * κ^(p.α - 1) - p.δ
    w = (1 - p.α) * κ^p.α
    return (; r, w, b = pension(w, p))
end

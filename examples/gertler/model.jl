#############################################################
# Gertler (1999) — workers retire, retirees die               #
#############################################################

# The perpetual-youth household with two stages of life. A worker earns the wage and retires with
# probability `1 − ω` each period; a retiree earns a small pension and survives with probability
# `γ`. Workers never die, so they save for a retirement of uncertain onset; retirees hold
# actuarially fair annuities, earning `(1 + r)/γ` on their wealth, and run it down. The mass of
# retirees who die is replaced by newborn workers at zero wealth, so the population is stationary.
#
# Household block, in time order:
#
#   Receipt ∘ ConsumptionSavings ∘ Retire ∘ ExogenousExit ∘ Entry
#
# Retirement comes after saving and before death, so the status that sets survival in `Exit` is the
# status that earns the annuity premium at the next `Receipt`: the annuity pool balances.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct GertlerParams
    β       :: Float64 = 0.96
    σ       :: Float64 = 2.0
    ω       :: Float64 = 0.975                 # probability a worker keeps working (expected 40 years)
    γ       :: Float64 = 0.90                  # probability a retiree survives (expected 10 years)
    pension :: Float64 = 0.20                  # retiree income, as a share of the wage
    N_w     :: Int     = 120
    w_max   :: Float64 = 40.0
end

Base.Broadcast.broadcastable(p::GertlerParams) = Ref(p)

const gertler_params = GertlerParams()

const WORKER, RETIREE = 1, 2

"Survival into next period by status."
survival(status, p) = status == WORKER ? 1.0 : p.γ

"""
Newborn mass that holds the population at one: in the stationary state workers number `e/(1 − ω)` and
retirees `γe/(1 − γ)`.
"""
newborn_mass(p) = 1 / (1 / (1 - p.ω) + p.γ / (1 - p.γ))


# Household chain assembly #
#--------------------------#

"""
Build the worker–retiree block `Receipt ∘ ConsumptionSavings ∘ Retire ∘ Exit ∘ Entry`. The savings
stage carries mass, cash on hand and consumption by wealth node and status; the block carries wealth
and population by status at the end of the period.
"""
function gertler_household(p = gertler_params)
    layout = GriddedLayout(
        :wealth  => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :status  => Discrete([WORKER, RETIREE]),
        :exiting => Discrete([0]))

    newborns = zeros(layout_size(layout))
    newborns[1, WORKER, 1] = newborn_mass(p)

    retire_matrix = [p.ω 0.0; 1 - p.ω 1.0]               # [after, before]: retirement is absorbing

    receipt = IncomeStage(layout;
        wealth_post = (; wealth, status, env) ->
            (1 + env.r) / survival(status, p) * wealth + env.w * (status == WORKER ? 1.0 : p.pension))
    savings = with_moments(ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)));
        mass        = at_start(1.0;           by = (:wealth, :status)),
        cash        = at_start(:wealth;       by = (:wealth, :status)),
        consumption = at_start(consumption(); by = (:wealth, :status)))
    retire  = MarkovStage(layout; axis = :status, transition_matrix = retire_matrix)
    exit    = ExogenousExit(layout; survival = (; status) -> survival(status, p), bequest = 0.0)
    entry   = EntryStage(layout; entry = newborns)

    hh = receipt ∘ savings ∘ retire ∘ exit ∘ entry
    return with_moments(hh;
        wealth = at_end(:wealth; by = :status),
        pop    = at_end(1.0; by = :status))
end

"Exogenous prices: the interest rate and the wage."
gertler_env(; r = 0.03, w = 1.0) = (; r, w)

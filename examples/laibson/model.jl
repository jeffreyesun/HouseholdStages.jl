##############################################################################
# Laibson (1997) — golden eggs: the illiquid asset as a commitment device    #
##############################################################################

# A consumer with deterministic income y_t holds a liquid asset x and an illiquid asset z, both paying
# R. In period t it consumes c_t ≤ y_t + R·x_{t−1}, and then splits what is left of all its wealth,
# y_t + R·(x_{t−1} + z_{t−1}) − c_t = x_t + z_t, with x_t, z_t ≥ 0: z can be consumed no earlier than
# next period. Its discount function is quasi-hyperbolic, {1, βδ, βδ², …} (1), and its selves play
# the subgame-perfect equilibrium. Section IV.A's income alternates, ȳ·e^{gt} in odd periods and
# y̲·e^{gt} in even ones, with δR = e^{ρg}; here utility is log (ρ = 1), so δ = e^g/R.
#
# The block is the economy normalised by e^{gt}: R̃ = R·e^{−g}, and the cash on hand m, the
# illiquid wealth a = R̃·z_{t−1} and the income are all divided by the trend. One period, in time order:
#
#   save   — `ConsumptionSavingsStage` on the liquid axis from cash on hand m to the cash left ℓ,
#            under βδ, the liquid asset's floor at the bottom of the grid;
#   lock   — `WealthChangeStage` moving everything saved into the illiquid asset with next period's
#            return, a ↦ R̃·(a + ℓ);
#   free   — `ContinuousArgmaxStage` choosing next period's liquid wealth R̃·x on the liquid axis,
#            at most what was saved, under the long-run value;
#   take   — `WealthChangeStage` taking it out of the illiquid asset, a ↦ a − R̃·x;
#   turn   — `MarkovStage` alternating the income;
#   earn   — `WealthChangeStage` adding next period's income to its liquid wealth.
#
# Each self maximises u(c) + βδ·W′ but passes back its long-run value W = u(c) + δ·W′, recovered
# by hand from its own value V as W = (V − (1 − β)·u(c))/β between periods. The trend adds
# g/(1 − δ) to W′ under log utility. The liquid and illiquid grids share one step, a whole fraction of
# the gap between the incomes, so the moves `take` and `earn` land on nodes.

using HouseholdStages


# Parameters #
#------------#

# Section IV.A's example and Figure II.
@kwdef struct LaibsonParams
    β      :: Float64 = 0.6
    R      :: Float64 = 1.04
    g      :: Float64 = 0.02
    y_odd  :: Float64 = 1.0                  # ȳ
    y_even :: Float64 = 0.8                  # y̲
    z0     :: Float64 = 3.0
    x0     :: Float64 = 0.0
    N_gap  :: Int     = 40                   # grid steps between the two incomes
    m_max  :: Float64 = 1.6                  # top of the cash-on-hand grid
    a_max  :: Float64 = 4.0                  # top of the illiquid grid
end

Base.Broadcast.broadcastable(p::LaibsonParams) = Ref(p)

const laibson_params = LaibsonParams()

"The long-run discount factor, from δR = e^{ρg} at ρ = 1."
long_run_δ(p) = exp(p.g) / p.R

"The detrended return R̃ = R·e^{−g}."
detrended_R(p) = p.R * exp(-p.g)

"The step of the liquid and illiquid grids, a whole fraction of the gap between the incomes."
grid_step(p) = (p.y_odd - p.y_even) / p.N_gap


# Household block assembly #
#--------------------------#

"""
The block's layouts: `cash` is the period's start, cash on hand on the liquid axis; `left` the
same with the liquid axis holding what is left after consumption, and later next period's liquid
wealth R̃·x. The income axis is the period's income, odd first.
"""
function laibson_layouts(p = laibson_params)
    h      = grid_step(p)
    n_liq  = round(Int, (p.m_max - p.y_even) / h) + 1
    n_ill  = round(Int, p.a_max / h) + 1
    income = :income => Discrete([p.y_odd, p.y_even])
    ill    = :illiquid => GriddedContinuous(0.0, p.a_max, n_ill)
    cash   = GriddedLayout(:liquid => GriddedContinuous(p.y_even, p.m_max, n_liq), ill, income)
    left   = GriddedLayout(:liquid => GriddedContinuous(0.0, p.m_max - p.y_even, n_liq), ill, income)
    return (; cash, left)
end

"""
Build the period, `save ∘ lock ∘ free ∘ take ∘ turn ∘ earn`, returned with its stages so the
driver can read each one's policy.
"""
function laibson_household(p = laibson_params)
    (; cash, left) = laibson_layouts(p)
    R̃    = detrended_R(p)
    save = ConsumptionSavingsStage(cash, left; axis = :liquid, β = p.β * long_run_δ(p),
                                   utility = CRRA(1))
    lock = WealthChangeStage(left; axis = :illiquid, wealth_post = (; liquid, illiquid) -> R̃ * (illiquid + liquid))
    free = ContinuousArgmaxStage(left; axis = :liquid,
                                 reward = (; before, after, illiquid) -> after <= illiquid ? 0.0 : typemin(Float64))
    take = WealthChangeStage(left; axis = :illiquid, wealth_post = (; liquid, illiquid) -> illiquid - liquid)
    turn = MarkovStage(left; axis = :income, transition_matrix = [0.0 1.0; 1.0 0.0])
    earn = WealthChangeStage(left, cash; axis = :liquid, wealth_post = (; liquid, income) -> liquid + income)
    return (; period = save ∘ lock ∘ free ∘ take ∘ turn ∘ earn, save, lock, free, take, turn, earn)
end

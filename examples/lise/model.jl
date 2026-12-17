######################################################################
# Lise (2013) — on-the-job search and precautionary saving             #
######################################################################
#
# A risk-averse worker saves in a riskless bond and searches on and off the job. Each period an
# employed worker loses the job with probability `δ`; then the worker receives an offer with
# probability `λ0` if unemployed or `λ1` if employed, drawn from the offer distribution `F`, and
# chooses between its current rung and the offered wage; then it receives its income and decides
# how much to save. Unemployment is the bottom rung of the `:wage` axis, paying the benefit `b`. A
# worker high on the ladder has the most to lose from a separation, so wealth and wages grow
# together; a richer unemployed worker can afford to wait for a better offer.
#
# Household block, time order: the Burdett–Mortensen ladder of `examples/burdett_mortensen` beside
# the saving of `examples/search_matching`:
#
#     Separation ∘ Offer ∘ Choose ∘ Forget ∘ Receipt ∘ ConsumptionSavings
#
# `Separation`         — `MarkovStage(:wage)`: an employed rung falls to the bottom with probability `δ`.
# `Offer`              — `MarkovStage(:offer)` growing an auxiliary axis from (none) to (none, w_1 … w_N);
#                        the offer probability reads the rung (`λ0` at the bottom, `λ1` above it).
# `Choose`             — `ArgmaxStage(:wage)`: keep the rung or move to the offered wage.
# `Forget`             — `ForgetfulSumStage(:offer)`.
# `Receipt`            — `WealthChangeStage`: cash on hand `(1+r)·a + wage`.
# `ConsumptionSavings` — `ConsumptionSavingsStage`: CRRA consumption, next-period wealth `a' ≥ 0`.
#
# The offer distribution is the caller's (here a log-normal on the offer grid); the interest rate
# is fixed: partial equilibrium.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct LiseParams
    β       :: Float64 = 0.95          # discount factor
    σ       :: Float64 = 2.0           # CRRA curvature
    r       :: Float64 = 0.03          # interest rate on the bond
    b       :: Float64 = 0.40          # income at the bottom rung (unemployed)
    δ       :: Float64 = 0.05          # separation probability
    λ0      :: Float64 = 0.40          # offer probability when unemployed
    λ1      :: Float64 = 0.15          # offer probability when employed
    offer_μ :: Float64 = log(0.9)      # log-normal offers: location
    offer_s :: Float64 = 0.35          # log-normal offers: log-scale
    N_w     :: Int     = 25            # number of offer wages
    w_lo    :: Float64 = 0.45
    w_hi    :: Float64 = 2.00
    N_a     :: Int     = 50            # wealth grid
    a_max   :: Float64 = 30.0
end

Base.Broadcast.broadcastable(p::LiseParams) = Ref(p)

const lise_params = LiseParams()


# Offer distribution and transitions as plain data #
#--------------------------------------------------#

"Offer wages and their log-normal probabilities, normalised on the grid."
function offer_grid(p = lise_params)
    wages = collect(range(p.w_lo, p.w_hi; length = p.N_w))
    dens  = @. exp(-(log(wages) - p.offer_μ)^2 / (2 * p.offer_s^2)) / wages
    return (wages, dens ./ sum(dens))
end

"The `:wage` rungs: unemployment (paying `b`) at the bottom, then the offer wages."
rungs(p = lise_params) = [p.b; first(offer_grid(p))]

"Separation `K[to, from]` on the rungs: every employed rung falls to the bottom with probability `δ`."
function separation_matrix(p = lise_params)
    n = p.N_w + 1
    K = [to == from ? (from == 1 ? 1.0 : 1 - p.δ) : 0.0 for to in 1:n, from in 1:n]
    K[1, 2:end] .= p.δ
    return K
end

"Offer draw `K[offer, none]`: no offer with probability `1−λ`, else wage `k` with probability `λ·F_k`."
offer_column(λ, F) = reshape([1 - λ; λ .* F], :, 1)

"The `:offer` coordinate of holding no offer, below every wage."
const NO_OFFER = -1.0


# Household block #
#-----------------#

"""
Build the Lise worker block
`MarkovStage(:wage) ∘ MarkovStage(:offer) ∘ ArgmaxStage(:wage) ∘ ForgetfulSumStage(:offer) ∘ WealthChangeStage ∘ ConsumptionSavingsStage`,
with unemployment, mean wealth, the wealth of the employed and the wealth marginal attached, and the
`Choose` stage's `choose_rung` policy tabulated on its start layout.
"""
function lise_household(p = lise_params)
    wages, F = offer_grid(p)
    wealth = :wealth => GriddedContinuous(0.0, p.a_max, p.N_a; spacing = :log)
    layout = GriddedLayout(wealth, :wage => Discrete(rungs(p)), :offer => Discrete([NO_OFFER]))
    full   = GriddedLayout(wealth, :wage => Discrete(rungs(p)), :offer => Discrete([NO_OFFER; wages]))

    separation = MarkovStage(layout; axis = :wage, transition_matrix = separation_matrix(p))
    offer      = MarkovStage(layout, full; axis = :offer,
                             transition_matrix = (; wage) -> offer_column(wage == p.b ? p.λ0 : p.λ1, F))
    choose     = ArgmaxStage(full; axis = :wage,
                             reward = (; before, after, offer) -> after == before || after == offer ? 0.0 : -Inf)
    choose     = with_moments(choose; choose_rung = policy((; wage_next) -> wage_next))
    forget     = ForgetfulSumStage(full; axis = :offer)
    receipt    = WealthChangeStage(layout; wealth_post = (; wealth, wage) -> (1 + p.r) * wealth + wage)
    savings    = ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)))

    hh = separation ∘ offer ∘ choose ∘ forget ∘ receipt ∘ savings
    return with_moments(hh;
        unemployment   = at_start((; wage) -> wage == p.b ? 1.0 : 0.0),
        mean_wealth    = at_start(:wealth),
        wealth_by_rung = at_start(:wealth; by = :wage),
        mass_by_rung   = at_start((; wage) -> 1.0; by = :wage),
        wealth_marg    = at_end(1.0; by = :wealth))
end

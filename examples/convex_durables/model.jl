######################################################################
# Durable goods with convex adjustment costs                          #
######################################################################

# A household holds liquid wealth `b` and a durable stock `d` that depreciates at
# rate `δ` and yields a service flow. Each period it faces income risk, picks next
# period's durable `d'` — buying the gross investment `i = d' − (1−δ)d` at price
# one and paying a convex adjustment cost `φ·i²`, both out of liquid wealth — and
# then splits what is left between consumption and liquid saving. Utility is
# Cobb–Douglas in nondurable consumption and the durable service, inside CRRA.
#
# This is the convex-cost stock choice of `capital_investment`, read as a household
# durable beside a savings choice. One choice sets two axes at once (the durable
# stock and the liquid balance), so it takes the auxiliary-choice-axis pattern of
# `durable_liquid` and `becker_tomes`. Household block (time order, `∘` runs the
# LEFT stage first):
#
#   IncomeShock ∘ Earn ∘ [ ChooseD' ∘ Pay ∘ SetDurable ∘ Forget ] ∘ ConsumeSave
#
# `IncomeShock` — `MarkovStage(:income)`: persistent idiosyncratic earnings.
# `Earn`        — `IncomeStage(:liquid)`: `b ↦ (1+r)b + w·y`.
# `ChooseD'`    — `ArgmaxStage` picks `d'` onto the auxiliary `:d_choice` axis.
#                 Its reward reads `:liquid` and `:durable` beside the move and is
#                 0 for an affordable `d'` (outlay at most `b − ε`), `-Inf`
#                 otherwise: the benefit is in the continuation, the cost is paid
#                 by the next stage. The durable grid is a geometric ladder on
#                 which `(1−δ)d` is the next node down, so zero investment (or a
#                 sale, from the lowest positive node) costs nothing and every
#                 cell has an affordable action.
# `Pay`         — `WealthChangeStage(:liquid)`: `b ↦ b − i − φ·i²` with
#                 `i = d' − (1−δ)d`, reading `:d_choice`, `:durable` and `:liquid`
#                 (floored at 0 on the unchosen, unaffordable levels).
# `SetDurable`  — `WealthChangeStage(:durable)`: `d ↦ d'`.
# `Forget`      — `ForgetfulSumStage(:d_choice)` collapses the auxiliary axis.
# `ConsumeSave` — `ConsumptionSavingsStage(:liquid)`: `c = b_post − b'`, utility
#                 over `c` and the durable service read from the `durable` axis.
#
# Prices are exogenous (partial equilibrium): the outer loop is one
# `solve_steady_state_given_env!`.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct ConvexDurablesParams
    β      :: Float64 = 0.94                     # discount factor
    σ      :: Float64 = 2.0                      # CRRA curvature over the consumption bundle
    α      :: Float64 = 0.30                     # Cobb–Douglas weight on the durable service
    s_0    :: Float64 = 0.05                     # service floor: service = d + s_0 (finite at d = 0)
    δ      :: Float64 = 0.10                     # durable depreciation
    φ      :: Float64 = 1.0                      # convex adjustment cost φ·i² on gross investment i
    ε      :: Float64 = 1e-3                     # liquid that must remain after paying for the durable
    r      :: Float64 = 0.03                     # liquid return
    w      :: Float64 = 1.0                      # wage
    y_grid :: Vector{Float64} = [0.6, 1.0, 1.6]  # income states
    P_y    :: Matrix{Float64} = [0.90 0.08 0.02;
                                 0.05 0.90 0.05;
                                 0.02 0.08 0.90] # row-stochastic income transitions
    N_b    :: Int     = 50                       # liquid grid points
    b_max  :: Float64 = 15.0
    N_d    :: Int     = 30                       # durable grid points: 0 and a geometric ladder of ratio 1/(1−δ)
    d_max  :: Float64 = 6.0
end

Base.Broadcast.broadcastable(p::ConvexDurablesParams) = Ref(p)

const convex_durables_params = ConvexDurablesParams()


# Preferences and the durable budget #
#------------------------------------#

"Flow utility, CRRA over the Cobb–Douglas bundle `c^(1−α)·(d + s_0)^α`."
u_bundle(c, d, p) = c <= 0 ? -Inf : u_crra(c^(1 - p.α) * (d + p.s_0)^p.α, Val(p.σ))

"""
Durable grid: zero and the ladder `d_max·(1−δ)^k`, so depreciated holding `(1−δ)d` is the next
node down and zero gross investment is available at every node above the lowest positive one.
"""
durable_grid(p) = [0.0; p.d_max .* (1 - p.δ) .^ (p.N_d - 2:-1:0)]

"Liquid outlay of moving the durable from `d` to `d_next`: gross investment plus its convex cost."
durable_outlay(d_next, d, p) = (i = d_next - (1 - p.δ) * d; i + p.φ * i^2)


# Household chain assembly #
#--------------------------#

"""
Build the convex-cost durable block
`MarkovStage(:income) ∘ IncomeStage(:liquid) ∘ ArgmaxStage(:d_choice) ∘ WealthChangeStage(:liquid)
∘ WealthChangeStage(:durable) ∘ ForgetfulSumStage(:d_choice) ∘ ConsumptionSavingsStage(:liquid)`,
with the mean liquid wealth, durable and income, the income marginal and mean durable by income, and
the mass at the top durable node attached as moments.
"""
function convex_durables_household(p = convex_durables_params)
    dgrid     = durable_grid(p)
    axes_base = (:liquid  => GriddedContinuous(0.0, p.b_max, p.N_b; spacing = :log),
                 :durable => GriddedContinuous(dgrid),
                 :income  => Discrete(p.y_grid))
    layout = GriddedLayout(axes_base..., :d_choice => Discrete([1]))              # singleton auxiliary axis
    full   = GriddedLayout(axes_base..., :d_choice => Discrete(collect(1:p.N_d))) # one level per d'

    shock  = MarkovStage(layout; axis = :income, transition_matrix = p.P_y')
    earn   = IncomeStage(layout; axis = :liquid, income_axis = :income)          # b ↦ (1+r)b + w·y
    choose = ArgmaxStage(layout, full; axis = :d_choice,                        # d' affordable from liquid
        reward = (; before, after, liquid, durable) ->
            durable_outlay(dgrid[Int(after)], durable, p) <= liquid - p.ε ? 0.0 : -Inf)
    pay    = WealthChangeStage(full; axis = :liquid,                            # b ↦ b − i − φ·i²
        wealth_post = (; d_choice, durable, liquid) ->
            max(liquid - durable_outlay(dgrid[Int(d_choice)], durable, p), 0.0))
    setdur = WealthChangeStage(full; axis = :durable,                           # d ↦ d'
        wealth_post = (; d_choice) -> dgrid[Int(d_choice)])
    forget = ForgetfulSumStage(full; axis = :d_choice)
    save   = ConsumptionSavingsStage(layout; β = p.β, axis = :liquid,
        utility = (; c, durable) -> u_bundle(c, durable, p))

    hh = shock ∘ earn ∘ choose ∘ pay ∘ setdur ∘ forget ∘ save
    return with_moments(hh;
        mean_liquid       = at_end(:liquid),
        mean_durable      = at_end(:durable),
        mean_income       = at_end(:income),
        mass_by_income    = at_end(1.0; by = :income),
        durable_by_income = at_end(:durable; by = :income),
        top_durable_mass  = at_end((; durable) -> durable == last(dgrid) ? 1.0 : 0.0))
end


# Exogenous prices (partial equilibrium) #
#----------------------------------------#

"Exogenous env: the liquid return and the wage (no market to clear)."
convex_durables_env(p = convex_durables_params) = (; r = p.r, w = p.w)

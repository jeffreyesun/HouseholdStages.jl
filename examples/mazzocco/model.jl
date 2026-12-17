##########################################################################
# Mazzocco (2007) — the limited-commitment intertemporal collective model #
##########################################################################

# Two members share private goods c1, c2 and a public good Q at price P, save in one safe asset at
# return R and live T periods; each draws its own income. They commit within a period but not to
# future plans, so in every period after the first each member's value must reach its reservation
# utility ū_i,t(a, ω), increasing in wealth (Assumption 4). In Marcet–Marimon form the state carries
# member 1's relative Pareto weight M, and the household is, period by period,
#
#     Move ∘ Receipt ∘ Savings ∘ Income
#
#   Move    — `DeterministicContinuousStage` on `:M`: the weight moved to the nearest one at which
#             both members meet their reservation utilities, read from `env`.
#   Receipt — `IncomeStage`: cash R·a + y1(ω) + y2(ω).
#   Savings — `ConsumptionSavingsStage`: the planner's choice of next wealth, its reward the
#             intratemporal split's value M·u1 + u2 of the expenditure.
#   Income  — `MarkovStage` on `:income`: both members' incomes, independent two-state chains.
#
# Each member's value follows the planner's policy through `Receipt ∘ Flow ∘ Follow ∘ Discount ∘
# Income`, and a single member's value, which sets its reservation utility, is the same spine
# without a partner. `steady_state.jl` runs the periods back by hand and moves the weight.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct MazzoccoParams
    T     :: Int     = 10        # periods of married life
    β     :: Float64 = 0.97      # both members' discount factor
    R     :: Float64 = 1.03      # gross return on savings
    γ     :: Float64 = 2.0       # both members' CRRA curvature, so the household is ISHARA
    ψ     :: Float64 = 0.15      # weight of the public good in each member's utility
    P     :: Float64 = 1.0       # price of the public good
    y_lo  :: Float64 = 0.6       # a member's low income
    y_hi  :: Float64 = 1.4       # a member's high income
    ρ     :: Float64 = 0.9       # probability a member's income stays where it is
    κ     :: Float64 = 0.5       # share of the household's wealth a member leaves with
    M0    :: Float64 = 1.0       # member 1's initial relative Pareto weight
    M_span :: Float64 = 10.0     # the weight grid runs over [M0/M_span, M0·M_span]
    b     :: Float64 = 1.0       # most a household may owe, until the last period, which ends at s_T ≥ 0
    a_max :: Float64 = 12.0
    N_w   :: Int     = 40        # wealth nodes above zero
    N_b   :: Int     = 5         # wealth nodes from −b to zero
    N_M   :: Int     = 12        # weight nodes on each side of M0
    # A household at its debt limit b, or a single member at κ·b, can repay it from low incomes.
    MazzoccoParams(fields...) = (p = new(fields...); @assert p.R * p.b < 2p.y_lo && p.R * p.κ * p.b < p.y_lo; p)
end

Base.Broadcast.broadcastable(p::MazzoccoParams) = Ref(p)

const mazzocco_params = MazzoccoParams()


# Grids and the income process #
#------------------------------#

"""
The wealth axis: `N_b` linear nodes from the debt limit `-limit` to zero, then `N_w` log-spaced
nodes to `a_max`, or the nodes from zero alone with `debt = false`.
"""
function wealth_axis(p = mazzocco_params; limit = p.b, debt = true)
    above = axisvalues(GriddedContinuous(0.0, p.a_max, p.N_w + 1; spacing = :log))
    return GriddedContinuous(debt ? vcat(range(-limit, 0.0; length = p.N_b)[1:end-1], above) : above)
end

"The weight axis, log-symmetric about M0 so that M0 is its middle node."
weight_axis(p = mazzocco_params) = GriddedContinuous(p.M0 .* exp.(range(-log(p.M_span), log(p.M_span); length = 2p.N_M + 1)))

"The joint income states (y1, y2), member 1's income varying slowest."
income_states(p = mazzocco_params) = [(y1, y2) for y1 in (p.y_lo, p.y_hi) for y2 in (p.y_lo, p.y_hi)]

"Member `i`'s income in joint state `ω`, the axis level 1 to 4."
member_income(ω, i, p = mazzocco_params) = income_states(p)[Int(ω)][i]

"The joint income kernel `K[to, from]`: each member's income stays with probability ρ, independently."
function income_kernel(p = mazzocco_params)
    one = [p.ρ 1-p.ρ; 1-p.ρ p.ρ]
    return permutedims(kron(one, one))
end

"The household layout over start-of-period wealth, the joint income state and member 1's weight."
household_layout(p = mazzocco_params; debt = true) =
    GriddedLayout(:wealth => wealth_axis(p; debt), :income => Discrete([1.0, 2.0, 3.0, 4.0]), :M => weight_axis(p))

"A single member's layout over its own wealth, down to the debt limit κ·b, and the joint income state."
single_layout(p = mazzocco_params; debt = true) =
    GriddedLayout(:wealth => wealth_axis(p; limit = p.κ * p.b, debt), :income => Discrete([1.0, 2.0, 3.0, 4.0]))


# The intratemporal split #
#-------------------------#

# With u_i(c, Q) = u(c) + ψ·u(Q), u CRRA of curvature γ, max M·u1(c1, Q) + u2(c2, Q) subject to
# c1 + c2 + P·Q = C gives c1 = M^{1/γ}·C/D, c2 = C/D, Q = (ψ̄/P)^{1/γ}·C/D, ψ̄ = (M + 1)·ψ, and the
# value D^γ·u(C), D = M^{1/γ} + 1 + ψ̄^{1/γ}·P^{(γ−1)/γ}. A single member is the case with no partner.

"The denominator D of the split at member 1's weight `M`; `married = false` is a single member."
split_scale(M, p; married = true) =
    married ? M^(1 / p.γ) + 1 + ((M + 1) * p.ψ)^(1 / p.γ) * p.P^((p.γ - 1) / p.γ) :
              1 + p.ψ^(1 / p.γ) * p.P^((p.γ - 1) / p.γ)

"The planner's value M·u1 + u2 of spending `c` at weight `M`."
planner_utility(c, M, p) = split_scale(M, p)^p.γ * u_crra(c, p.γ)

"A single member's value of spending `c` on its own goods."
single_utility(c, p) = split_scale(1.0, p; married = false)^p.γ * u_crra(c, p.γ)

"Member `i`'s utility u(c_i) + ψ·u(Q) when the household spends `c` at weight `M`."
function member_utility(c, M, i, p)
    x = c / split_scale(M, p)
    own = i == 1 ? M^(1 / p.γ) * x : x
    return u_crra(own, p.γ) + p.ψ * u_crra(((M + 1) * p.ψ / p.P)^(1 / p.γ) * x, p.γ)
end


# Blocks #
#--------#

"The cash on hand R·a plus the incomes the joint state gives, both members' or member `i`'s alone."
receipt(layout, p; member = 0) = IncomeStage(layout; axis = :wealth,
    wealth_post = (; wealth, income) -> p.R * wealth +
        (member == 0 ? member_income(income, 1, p) + member_income(income, 2, p) : member_income(income, member, p)))

"The income draw for next period."
income_draw(layout, p) = MarkovStage(layout; axis = :income, transition_matrix = income_kernel(p))

"""
The planner's period `Receipt ∘ Savings ∘ Income` at the weight the period starts with after the
move: next wealth chosen to maximise D(M)^γ·u(c) plus β times the continuation M·V1′ + V2′. The
last period's saving lands on nonnegative wealth, s_T ≥ 0.
"""
function mazzocco_household(p = mazzocco_params; last = false)
    layout, next = household_layout(p), household_layout(p; debt = !last)
    savings = ConsumptionSavingsStage(layout, next; β = p.β, utility = (; c, M) -> planner_utility(c, M, p))
    return receipt(layout, p) ∘ savings ∘ income_draw(next, p)
end

"""
The move of the weight at the start of a period: each cell's M to `env.moved`, the weight nearest it
at which both members' values reach their reservation utilities.
"""
weight_move(p = mazzocco_params) = DeterministicContinuousStage(household_layout(p); axis = :M, destination = FromEnv(:moved))

"""
A member's value along the planner's policy, `Receipt ∘ Flow ∘ Follow ∘ Discount ∘ Income`: the flow
utility `env.flow` at cash on hand, the move to the saving `env.saving` the planner chose there, then
β and the income draw.
"""
function member_block(p = mazzocco_params)
    layout = household_layout(p)
    flow   = UtilityStage(layout; utility = FromEnv(:flow))
    follow = DeterministicContinuousStage(layout; axis = :wealth, destination = FromEnv(:saving))
    return receipt(layout, p) ∘ flow ∘ follow ∘ TimeDiscountingStage(layout; β = p.β) ∘ income_draw(layout, p)
end

"Member `i` living alone on its own income, `Receipt ∘ Savings ∘ Income` without a partner, s_T ≥ 0 in the `last` period."
function single_block(i, p = mazzocco_params; last = false)
    layout, next = single_layout(p), single_layout(p; debt = !last)
    savings = ConsumptionSavingsStage(layout, next; β = p.β, utility = (; c) -> single_utility(c, p))
    return receipt(layout, p; member = i) ∘ savings ∘ income_draw(next, p)
end

"A member leaving with the share κ of the household's wealth, from the household's wealth axis to its own."
leaving(p = mazzocco_params) =
    WealthChangeStage(GriddedLayout(:wealth => wealth_axis(p), :income => Discrete([1.0, 2.0, 3.0, 4.0])), single_layout(p);
                      axis = :wealth, wealth_post = (; wealth) -> p.κ * wealth)


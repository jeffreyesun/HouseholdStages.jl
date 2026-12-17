###########################################################################
# Lagos and Wright (2005), "A Unified Framework for Monetary Theory and   #
# Policy Analysis"                                                        #
###########################################################################

# Each period has two markets. In the decentralised market (DM) agents meet at random: with
# probability ασ an agent wants the special good and meets someone who can make it (a buyer),
# with probability ασ it can make the good for someone who wants it (a seller), and otherwise
# it does not trade. Buyers have no credit, so they pay with money; the terms (q, d), the
# quantity and the real payment, are set by generalised Nash bargaining with buyer power θ.
# In the centralised market (CM) every agent consumes X, works H at linear disutility and
# chooses the money it carries into the next DM. With real balances z valued at this period's
# price, money growing at the gross rate γ and a lump-sum transfer T = (γ − 1)·Z,
#
#     W(z) = U(X*) − X* + z + T + max_{z′} [ −γ·z′ + β·V(z′) ],
#     V(z) = ασ·[ u(q(z)) + W(z − d(z)) ] + ασ·[ −c(q(Z)) + W(z + d(Z)) ] + (1 − 2ασ)·W(z).
#
# W is linear in z, so each party's surplus is linear in the payment and the bargain is the
# static problem max_{q,d} [u(q) − d]^θ·[d − c(q)]^(1−θ) s.t. d ≤ z. Its solution depends on
# the buyer's balances alone: q = q* and d = g(q*) when z ≥ g(q*), else d = z and g(q) = z, with
#
#     g(q) = [θ·c(q)·u′(q) + (1 − θ)·u(q)·c′(q)] / [θ·u′(q) + (1 − θ)·c′(q)].
#
# The caller computes those terms in closed form and the block reads them from closures; a
# seller meets a buyer holding the aggregate Z, which the block reads from `env`. The
# within-period problem, in time order:
#
#     Meet ∘ Trade ∘ Pay ∘ Close ∘ Rebalance ∘ Discount
#
#   Meet      — `MarkovStage` on `:role`: the agent becomes a buyer, a seller or idle.
#   Trade     — `UtilityStage`: a buyer gets u(q(z)), a seller pays c(q(Z)).
#   Pay       — `WealthChangeStage`: a buyer's balances fall by d(z), a seller's rise by d(Z).
#   Close     — `ForgetfulSumStage` on `:role`: the DM is over.
#   Rebalance — `ContinuousArgmaxStage` on `:wealth`: the CM's payoff z + T − γ·z′ + U(X*) − X*
#               on the move z → z′; quasi-linearity lets labour absorb any z′ − z.
#   Discount  — `TimeDiscountingStage(β)`.
#
# The CM's payoff does not depend on z beyond the linear term, so every agent chooses the same
# z′ and the distribution entering the DM is degenerate, as in the paper. The block does not
# assume this; `steady_state.jl` reads it off Λ.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct LagosWrightParams
    β :: Float64 = 0.97        # discount factor
    α :: Float64 = 1.0         # probability of a DM meeting
    σ :: Float64 = 0.5         # probability a meeting is a single coincidence each way
    θ :: Float64 = 1.0         # buyer's bargaining power
    η :: Float64 = 0.3         # curvature of u(q) = [(q + b)^(1−η) − b^(1−η)]/(1 − η)
    b :: Float64 = 1e-4        # shift keeping u(0) = 0 finite in slope
    B :: Float64 = 2.0         # CM utility U(X) = B·log X, so X* = B
    γ :: Float64 = 1.05        # gross money growth rate, > β

    N_z   :: Int     = 400     # real-balance grid
    z_max :: Float64 = 3.0
end

Base.Broadcast.broadcastable(p::LagosWrightParams) = Ref(p)

const lagos_wright_params = LagosWrightParams()


# Preferences and the bargaining solution #
#-----------------------------------------#

"DM utility `u(q) = [(q + b)^(1−η) − b^(1−η)]/(1 − η)`."
dm_utility(q, p = lagos_wright_params) = ((q + p.b)^(1 - p.η) - p.b^(1 - p.η)) / (1 - p.η)

"Marginal DM utility `u′(q)`."
dm_marginal(q, p = lagos_wright_params) = (q + p.b)^(-p.η)

"The seller's cost `c(q) = q`."
dm_cost(q) = q

"The efficient quantity `q*`, where `u′(q*) = c′(q*) = 1`."
q_star(p = lagos_wright_params) = 1 - p.b

"The real payment `g(q)` the bargain asks for `q` when the buyer's balances bind."
payment(q, p = lagos_wright_params) =
    (p.θ * dm_cost(q) * dm_marginal(q, p) + (1 - p.θ) * dm_utility(q, p)) / (p.θ * dm_marginal(q, p) + 1 - p.θ)

"What the buyer pays out of real balances `z`: all of it, up to the payment for `q*`."
dm_payment(z, p = lagos_wright_params) = min(z, payment(q_star(p), p))

"""
The quantity a buyer holding real balances `z` gets: `q*` when `z ≥ g(q*)`, else the `q` with
`g(q) = z`, found by bisection on `[0, q*]` (`g` is increasing there).
"""
function dm_quantity(z, p = lagos_wright_params)
    lo, hi = zero(z), one(z) * q_star(p)
    z >= payment(hi, p) && return hi
    for _ in 1:60
        mid = (lo + hi) / 2
        payment(mid, p) < z ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

"The CM's constant flow `U(X*) − X*` at `X* = B`."
cm_surplus(p = lagos_wright_params) = p.B * log(p.B) - p.B


# Household chain assembly #
#--------------------------#

"""
Build the Lagos–Wright block `Meet ∘ Trade ∘ Pay ∘ Close ∘ Rebalance ∘ Discount` over
`(wealth, role)`, where `wealth` is real balances and `role` is `:idle` outside the DM. `env`
carries the money growth rate `γ`, the transfer `T` and the aggregate balances `Z` a seller's
partner holds. Attaches `Z_held = ∫ z dΛ`, the balances carried into the next DM.
"""
function lagos_wright_household(p = lagos_wright_params)
    balances = GriddedContinuous(0.0, p.z_max, p.N_z)
    cm = GriddedLayout(:wealth => balances, :role => Discrete([:idle]))
    dm = GriddedLayout(:wealth => balances, :role => Discrete([:idle, :buyer, :seller]))
    meet_prob = p.α * p.σ

    meet  = MarkovStage(cm, dm; axis=:role, transition_matrix=reshape([1 - 2meet_prob, meet_prob, meet_prob], 3, 1))
    trade = UtilityStage(dm; utility=(; wealth, role, env) ->
        role == :buyer  ?  dm_utility(dm_quantity(wealth, p), p) :
        role == :seller ? -dm_cost(dm_quantity(env.Z, p)) : 0.0)
    pay   = WealthChangeStage(dm; wealth_post=(; wealth, role, env) ->
        role == :buyer  ? wealth - dm_payment(wealth, p) :
        role == :seller ? wealth + dm_payment(env.Z, p) : wealth)
    close = ForgetfulSumStage(dm; axis=:role)
    rebalance = ContinuousArgmaxStage(cm; axis=:wealth,
        reward=(; before, after, env) -> before + env.T - env.γ * after + cm_surplus(p))
    discount  = TimeDiscountingStage(cm; β=p.β)

    hh = meet ∘ trade ∘ pay ∘ close ∘ rebalance ∘ discount
    return moments_at_end(hh; Z_held=:wealth)
end


# Env (plain function, no AbstractBlock) #
#----------------------------------------#

"The env at money growth `γ` and aggregate real balances `Z`: the transfer is `T = (γ − 1)·Z`."
lagos_wright_env(Z, γ = lagos_wright_params.γ) = (; γ, Z, T=(γ - 1) * Z)

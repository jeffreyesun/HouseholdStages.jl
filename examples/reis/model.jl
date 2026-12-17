###########################################################################
# Reis (2006), "Inattentive Producers"                                  #
###########################################################################

# Information is costly. A producer pays a planning cost K to take in all current information, and at
# that planning date sets a price plan, the path of prices it will charge, and when to plan next. In
# between it sees nothing and follows the plan. Its profit loss is the paper's second-order
# approximation, −(p − p*)², and its desired price p* is a random walk with drift, the log of the
# paper's geometric Brownian motion in marginal cost. The plan charges E[p*_t] given what the producer
# saw at its last plan, a path rising with the drift.
#
# The paper's planning cost K(s) depends on the state, so its optimal inattentiveness depends on the
# state at the last plan, and its stationary distribution of inattentiveness presumes that
# the time between plans varies. Here the cost is a persistent Markov state the producer sees only when
# it plans. With one cost level every producer would plan every d* quarters in lockstep, and the
# distribution would cycle rather than settle.
#
# Under a random walk the loss depends on p* only through its change since the last plan, so the
# block carries that change, the gap z = p*_t − p*_{last plan}, and the price relative to p* at the
# last plan. Two states are hidden between plans, the gap and the cost; the producer knows its
# vintage, the quarters since its last plan, and `seen`, the cost at its last plan. Each hidden axis
# gets a `MarkovStage` redrawing it from the producer's belief, the exact posterior given what it knows,
# after the choice that must not read it and before the first stage that does. Backward, it averages V
# under the belief, so the choice reads only what the producer knows. Forward, at the steady state it
# moves no mass: both choices read only the vintage and `seen`, so the producers at each (vintage,
# seen) hold the gap and the cost in the belief's proportions. The driver checks both redraws to the
# solver's tolerance.
# The block is for the steady state, not impulse responses: along a transition with a surprise to p*
# or to the cost, a redraw would overwrite the truth with the belief.
#
# One pass is one quarter, in time order:
#
#     Shock ∘ Drift ∘ Age ∘ Plan ∘ Guess ∘ Learn ∘ Note ∘ Reset ∘ Pay ∘ Price ∘ Belief ∘ Loss ∘ Discount
#
#   Shock    — `MarkovStage` on `:gap`: p* moves by μ ± σ, so the gap does.
#   Drift    — `MarkovStage` on `:cost`: the planning cost keeps its level, or with probability ε is
#              redrawn.
#   Age      — `MarkovStage` on `:vintage`: one quarter older, the oldest level absorbing.
#   Plan     — `ArgmaxStage` on `:act`: keep the plan, or plan afresh. At the oldest vintage J the
#              producer must plan.
#   Guess    — `MarkovStage` on `:cost`: the cost redrawn from the producer's belief given (seen, vintage).
#   Learn    — `MarkovStage` on `:gap`: a producer that plans sees p*, and its gap is 0.
#   Note     — `MarkovStage` on `:seen`: a producer that plans records the cost.
#   Reset    — `MarkovStage` on `:vintage`: a producer that plans is at vintage 0.
#   Pay      — `UtilityStage`: a producer that plans pays the cost.
#   Price    — `ArgmaxStage` on `:price`: the plan's price this quarter, at no cost.
#   Belief   — `MarkovStage` on `:gap`: the gap redrawn from the producer's belief given its vintage.
#   Loss     — `UtilityStage`: −(price − gap)².
#   Discount — `TimeDiscountingStage`.

using HouseholdStages
using LinearAlgebra: I


# Parameters #
#------------#

# A quarter a pass. μ is a 2% annual drift in p*. The three planning costs, near 4.5σ², 8σ² and 12.5σ²,
# make the paper's approximation √(2K/σ²) 3, 4 and 5 quarters, around its calibrated inattentiveness of
# a year. μ and σ are whole multiples of the grid step h, so every gap a producer can reach lies on the
# grid and the plan's prices E[gap] = μj are nodes.
@kwdef struct ReisParams
    μ         :: Float64 = 0.005      # quarterly drift of p*
    σ         :: Float64 = 0.01       # its quarterly innovation, ±σ with equal odds
    K         :: Vector{Float64} = [4.5e-4, 8e-4, 1.25e-3]   # planning costs, in units of the loss
    ε         :: Float64 = 0.05       # quarterly chance the cost is redrawn, uniformly over its levels
    β         :: Float64 = 0.99
    h         :: Float64 = 0.005      # step of the gap and price grids
    N_vintage :: Int     = 9          # vintages 0, …, J, J = N_vintage − 1
end

Base.Broadcast.broadcastable(p::ReisParams) = Ref(p)

const reis_params = ReisParams()


# Transitions and beliefs #
#-------------------------#

"The gap grid, every change in p* reachable in J quarters, in steps of h."
function gap_grid(p=reis_params)
    J = p.N_vintage - 1
    return collect(range((p.μ - p.σ) * J, (p.μ + p.σ) * J; step=p.h))
end

"""
The `[to, from]` transition of the gap over a quarter: by μ + σ or μ − σ with equal odds, clamped at
the grid's ends, which no producer reaches within J quarters.
"""
function walk_matrix(p, n)
    up, down = round(Int, (p.μ + p.σ) / p.h), round(Int, (p.μ - p.σ) / p.h)
    T = zeros(n, n)
    for i in 1:n
        T[clamp(i + up, 1, n), i]   += 0.5
        T[clamp(i + down, 1, n), i] += 0.5
    end
    return T
end

"The `[to, from]` cost transition: keep the level, or with probability ε draw one uniformly."
cost_matrix(ε, m) = (1 - ε) * Matrix(1.0I, m, m) .+ ε / m

"The `[to, from]` matrix moving every level to the distribution `col`."
redraw(col) = repeat(col, 1, length(col))

"The `[to, from]` matrix moving every level to level `i` of `n`."
record(i, n) = redraw(float.((1:n) .== i))

"The `[to, from]` vintage transition: one quarter older, J absorbing."
function aging_matrix(N_vintage)
    A = zeros(N_vintage, N_vintage)
    for k in 1:N_vintage
        A[min(k + 1, N_vintage), k] = 1.0
    end
    return A
end

"""
The plan's reward `[after, before]` on `:act` (0 keep, 1 plan) at vintage `j`: both are free here, the
cost being paid where it is known, and at the oldest vintage J keeping is not available.
"""
plan_reward(j, J) = [a == 1 && j == J ? -Inf : 0.0 for a in 1:2, b in 1:2]


# Producer block assembly #
#-------------------------#

"""
Build the Reis producer block over `(gap, vintage, cost, seen, act, price)`, one pass a quarter.
Attaches the share planning, the vintage shares by the cost last seen, the plan's price and squared gap
by vintage, and the joint distribution entering and leaving each belief redraw, whose agreement is the
check that it moves no mass.
"""
function reis_firm(p=reis_params)
    z = gap_grid(p)
    n, m, J = length(z), length(p.K), p.N_vintage - 1
    i₀ = findfirst(v -> abs(v) < p.h / 2, z)
    T, Q = walk_matrix(p, n), cost_matrix(p.ε, m)
    gap_belief  = [(T^j)[:, i₀] for j in 0:J]
    cost_belief = [Q^j for j in 0:J]
    at(K) = findfirst(==(K), p.K)
    layout = GriddedLayout(
        :gap     => Discrete(z),
        :vintage => Discrete(collect(0:J)),
        :cost    => Discrete(p.K),
        :seen    => Discrete(p.K),
        :act     => Discrete([0, 1]),
        :price   => Discrete(z),
    )
    everything = axisnames(layout)
    same(k) = Matrix(1.0I, k, k)

    shock = MarkovStage(layout; axis=:gap, transition_matrix=T)
    drift = MarkovStage(layout; axis=:cost, transition_matrix=Q)
    age   = MarkovStage(layout; axis=:vintage, transition_matrix=aging_matrix(p.N_vintage))
    plan  = with_moments(ArgmaxStage(layout; axis=:act, reward=(; vintage) -> plan_reward(vintage, J));
        planning=at_end(:act))
    guess = with_moments(MarkovStage(layout; axis=:cost,
            transition_matrix=(; seen, vintage) -> redraw(cost_belief[vintage+1][:, at(seen)]));
        pre_guess=at_start(1.0; by=everything), post_guess=at_end(1.0; by=everything))
    learn = MarkovStage(layout; axis=:gap, transition_matrix=(; act) -> act == 1 ? record(i₀, n) : same(n))
    note  = MarkovStage(layout; axis=:seen,
        transition_matrix=(; act, cost) -> act == 1 ? record(at(cost), m) : same(m))
    reset = MarkovStage(layout; axis=:vintage,
        transition_matrix=(; act) -> act == 1 ? record(1, J + 1) : same(J + 1))
    pay   = UtilityStage(layout; utility=(; act, cost) -> -act * cost)
    price = ArgmaxStage(layout; axis=:price, reward=zeros(n, n))
    belief = with_moments(MarkovStage(layout; axis=:gap,
            transition_matrix=(; vintage) -> redraw(gap_belief[vintage+1]));
        pre_belief=at_start(1.0; by=everything), post_belief=at_end(1.0; by=everything))
    loss     = UtilityStage(layout; utility=(; gap, price) -> -(price - gap)^2)
    discount = TimeDiscountingStage(layout; β=p.β)

    chain = shock ∘ drift ∘ age ∘ plan ∘ guess ∘ learn ∘ note ∘ reset ∘ pay ∘ price ∘ belief ∘ loss ∘ discount
    return with_moments(chain;
        mass_by_vintage=at_end(1.0; by=:vintage),
        mass_by_vintage_seen=at_end(1.0; by=(:vintage, :seen)),
        price_by_vintage=at_end(:price; by=:vintage),
        gap2_by_vintage=at_end((; gap, price) -> (price - gap)^2; by=:vintage),
        mean_loss=at_end((; gap, price) -> (price - gap)^2))
end

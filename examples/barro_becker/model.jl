###########################################################
# Barro and Becker (1989) — fertility and dynastic altruism #
###########################################################

# An adult enters with inherited wealth `b`, earns `w`, and chooses the number of children `n` and
# the bequest left to each. Raising a child costs `θ` goods; altruism toward each child falls with
# their number, so the dynasty's value is
#
#     V(b) = max_{n, b'} u(c) + α·n^(1−ε)·V(b'),     c = (1+r)b + w − θn − n·b',
#
# with `u(c) = c^(1−σ)/(1−σ)`, `0 < σ < 1` so that utility is positive and more children raise it.
# A generation is one period. Time order, `∘` running the left stage first:
#
#   Earn ∘ ChooseN ∘ Rear ∘ Bequeath ∘ Weigh ∘ Split ∘ Forget
#
# `ChooseN` puts the number of children on an auxiliary `:n` axis, `Bequeath` chooses the total
# bequest `n·b'` with the altruism factor `α` as its discount, `Weigh` scales the continuation by
# `n^(1−ε)` and the mass by births `n / n̄`, and `Split` divides the bequest among the children.
# `n̄`, the mean number of children, reaches the block through `env.nbar`; the caller iterates it
# across generations until it equals the births the block produces, so the measure stays a
# distribution while the population grows at rate `n̄`.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct BarroBeckerParams
    σ     :: Float64 = 0.3                 # curvature of u, below 1 so that u > 0
    α     :: Float64 = 0.4                 # altruism toward a single child
    ε     :: Float64 = 0.2                 # elasticity of altruism with respect to n
    r     :: Float64 = 1.75                # net return on wealth per generation
    w     :: Float64 = 1.0                 # earnings per adult
    θ     :: Float64 = 0.50                # goods cost of raising a child
    N_n   :: Int     = 41                  # fertility grid points
    n_min :: Float64 = 0.5
    n_max :: Float64 = 2.5
    N_b   :: Int     = 80                  # wealth grid points
    b_max :: Float64 = 30.0                # holds cash on hand (1+r)b + w as well as wealth
end

Base.Broadcast.broadcastable(p::BarroBeckerParams) = Ref(p)

const barro_becker_params = BarroBeckerParams()

fertility_grid(p::BarroBeckerParams) = collect(range(p.n_min, p.n_max; length = p.N_n))

"Steady-state fertility from the dynasty's Euler equation, `α·(1+r)·n^(−ε) = 1`."
euler_fertility(p::BarroBeckerParams) = (p.α * (1 + p.r))^(1 / p.ε)


# Household block #
#-----------------#

"""
The Barro–Becker dynasty: earn, choose the number of children, pay their rearing cost, choose the
total bequest, weigh the continuation and the mass by the children, split the bequest, collapse
the `:n` axis. Moments: mean wealth and total mass at the end, and births per adult where they are
chosen.
"""
function barro_becker_household(p = barro_becker_params)
    ngrid  = fertility_grid(p)
    wealth = :wealth => GriddedContinuous(0.0, p.b_max, p.N_b; spacing = :log)
    layout = GriddedLayout(wealth, :n => Discrete([1]))
    full   = GriddedLayout(wealth, :n => Discrete(collect(1:p.N_n)))

    earn     = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, env) -> (1 + env.r) * wealth + env.w)
    choose_n = ArgmaxStage(layout, full; axis = :n,
        reward = (; wealth) -> [wealth > p.θ * n ? 0.0 : -Inf for n in ngrid, _ in 1:1])
    rear     = WealthChangeStage(full; axis = :wealth,
        wealth_post = (; wealth, n) -> wealth - p.θ * ngrid[n])
    bequeath = ConsumptionSavingsStage(full; β = p.α, axis = :wealth,
        utility = (; c) -> u_crra(c, Val(p.σ)))
    weigh    = PointwiseScaleStage(full;
        backward = (; n) -> ngrid[n]^(1 - p.ε),
        forward  = (; n, env) -> ngrid[n] / env.nbar)
    weigh    = with_moments(weigh; births = at_start((; n) -> ngrid[n]))
    split    = WealthChangeStage(full; axis = :wealth,
        wealth_post = (; wealth, n) -> wealth / ngrid[n])
    forget   = ForgetfulSumStage(full; axis = :n)

    hh = earn ∘ choose_n ∘ rear ∘ bequeath ∘ weigh ∘ split ∘ forget
    return moments_at_end(hh; mean_b = :wealth, mass_out = 1.0)
end

barro_becker_env(nbar, p = barro_becker_params) = (; p.r, p.w, nbar)

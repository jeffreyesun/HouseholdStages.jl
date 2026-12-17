######################################################################
# Jones and Schoonbroodt (2010) — fertility in altruistic dynasties   #
######################################################################

# A Barro–Becker dynasty in per-capita terms, detrended by wage growth `g`. One period is one
# generation. An adult with assets `k` earns `w`, chooses how many children `n` to have, pays a goods
# cost `θ` per child, consumes `c`, and leaves each child the bequest `k'`:
#
#   V(k) = max u(c) + β n^{1-ε} (1+g)^{1-σ} V(k')   s.t.  c + n θ + n (1+g) k' = (1+r) k + w.
#
# The altruism weight `β n^{1-ε}` falls per child as the number of children rises, and `σ < 1` keeps
# utility positive. With `ε < σ < 1` a richer dynasty spreads its bequest over more children, which
# holds per-capita assets at their steady state. The chain, `∘` running the left stage first:
#
#   earn ∘ choose_n ∘ rear ∘ save ∘ weigh ∘ split ∘ forget
#
# `earn`     — `IncomeStage`: assets become cash on hand `(1+r) k + w`.
# `choose_n` — `ArgmaxStage` picks the number of children onto the `:n` axis; its reward is zero
#              where cash covers the rearing cost and rules the choice out where it does not, the
#              cost and the benefit of children arriving through the stages that follow.
# `rear`     — `WealthChangeStage` pays the rearing cost `θ n`.
# `save`     — `ConsumptionSavingsStage` chooses the total bequest `B = n (1+g) k'` and consumes
#              the rest, discounting by `β`.
# `weigh`    — `PointwiseScaleStage` multiplies the continuation by the altruism weight
#              `n^{1-ε} (1+g)^{1-σ}` and the mass by the birth rate relative to its mean, `n / n̄`.
# `split`    — `WealthChangeStage` divides the bequest among the children, `k' = B / (n (1+g))`.
# `forget`   — `ForgetfulSumStage` collapses `:n`, so the children start the next generation.
#
# Λ is the distribution of adults over assets, mass weighted by births. The mean birth rate `n̄`
# reaches the stage only through `env`; the caller iterates it across generations until it equals
# the mean number of children per adult, at which point mass is conserved.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct JonesSchoonbroodtParams
    σ     :: Float64 = 0.6      # CRRA curvature (< 1: utility positive)
    β     :: Float64 = 0.5      # altruism toward one child (per generation)
    ε     :: Float64 = 0.5      # elasticity of altruism in the number of children
    r     :: Float64 = 1.09     # interest per generation (3% a year over 25 years)
    g     :: Float64 = 0.0      # wage growth per generation
    w     :: Float64 = 1.0      # wage
    θ     :: Float64 = 0.8      # goods cost per child
    # Grids
    N_k   :: Int     = 120
    k_max :: Float64 = 14.0
    n_min :: Float64 = 0.6
    n_max :: Float64 = 1.8
    N_n   :: Int     = 49
end

Base.Broadcast.broadcastable(p::JonesSchoonbroodtParams) = Ref(p)

const jones_schoonbroodt_params = JonesSchoonbroodtParams()

"The number-of-children grid."
fertility_grid(p) = collect(range(p.n_min, p.n_max; length = p.N_n))

"Steady-state fertility from the Euler equation, `β (1+r) (1+g)^{-σ} n^{-ε} = 1`."
euler_fertility(p) = (p.β * (1 + p.r) / (1 + p.g)^p.σ)^(1 / p.ε)

"Steady-state bequest per child from the fertility first-order condition at the Euler fertility."
function euler_bequest(p)
    n, R, G = euler_fertility(p), 1 + p.r, 1 + p.g
    a = (1 - p.ε) * G / ((1 - p.σ) * (R - n * G))
    return (a * (p.w - n * p.θ) - p.θ) / (G - a * (R - n * G))
end


# Household chain #
#-----------------#

"""
The Jones–Schoonbroodt dynasty: the adult chooses the number of children on the `:n` axis and the
total bequest by consumption-savings, the bequest is split among the children and the mass scaled
by births relative to `env.nbar`. Attaches the mean number of children, consumption and assets.
"""
function jones_schoonbroodt_household(p = jones_schoonbroodt_params)
    ngrid  = fertility_grid(p)
    wealth = :wealth => GriddedContinuous(0.0, p.k_max, p.N_k; spacing = :log)
    layout = GriddedLayout(wealth, :n => Discrete([1]))                    # `:n` holds an index into `ngrid`
    full   = GriddedLayout(wealth, :n => Discrete(collect(1:p.N_n)))

    earn     = IncomeStage(layout; axis = :wealth,
        wealth_post = (; wealth, env) -> (1 + env.r) * wealth + env.w)
    choose_n = ArgmaxStage(layout, full; axis = :n,                      # rules out children it cannot pay for
        reward = (; wealth) -> reshape(ifelse.(p.θ .* ngrid .< wealth, 0.0, -Inf), :, 1))
    rear     = WealthChangeStage(full; axis = :wealth,
        wealth_post = (; wealth, n) -> wealth - p.θ * ngrid[Int(n)])
    save     = with_moments(ConsumptionSavingsStage(full; β = p.β, axis = :wealth,
            utility = (; c) -> u_crra(c, Val(p.σ)));
        mean_n = at_start((; n) -> ngrid[Int(n)]),
        mean_c = at_start(consumption()))
    weigh    = PointwiseScaleStage(full;
        backward = (; n) -> ngrid[Int(n)]^(1 - p.ε) * (1 + p.g)^(1 - p.σ),
        forward  = (; n, env) -> ngrid[Int(n)] / env.nbar)
    split    = WealthChangeStage(full; axis = :wealth,
        wealth_post = (; wealth, n) -> wealth / (ngrid[Int(n)] * (1 + p.g)))
    forget   = ForgetfulSumStage(full; axis = :n)

    hh = earn ∘ choose_n ∘ rear ∘ save ∘ weigh ∘ split ∘ forget
    return moments_at_end(hh;
        mean_k      = :wealth,
        births_mass = 1.0)
end

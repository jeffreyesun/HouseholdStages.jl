#####################################################
# Gertler and Karadi (2011) — the banker's problem  #
#####################################################

# A banker with net worth `n` raises deposits at the riskless gross rate `R` and buys assets
# earning `R_k`. Leverage `φ` (assets over net worth) moves net worth to
#
#     n' = [(R_k − R)·φ + R]·n.
#
# Each period the banker survives with probability `σ`; an exiting banker pays its net worth to
# the household, and a new banker enters with startup net worth `n₀`, so the mass of bankers
# stays 1. The banker's value is
#
#     V(n) = max_φ β·[(1−σ)·n' + σ·V(n')]    subject to    θ·φ·n ≤ V(n),
#
# the incentive constraint: a banker can divert a share `θ` of its assets, so depositors lend
# only while the franchise value is at least what diversion would yield. With `R_k > R` the
# banker wants unbounded leverage, so the constraint binds and sets leverage.
#
# The block takes the leverage cap `φ̄` from `env` and chooses a share of it on a discrete
# auxiliary axis, the shares above 1 ruled out (reward −Inf). The incentive constraint is a
# fixed point the caller closes: guess `φ̄`, solve, read `V(n)/n` off the solved value, set
# `φ̄ = V(n)/(θ·n)`, repeat. The spread `R_k − R` is the caller's too.
#
# Chain, in time order (`∘` runs the left stage first in the forward sweep):
#
#     Choose ∘ Invest ∘ Forget ∘ Discount ∘ ExogenousExit ∘ Entry
#
# `Choose`   — `ArgmaxStage` on `:lev_choice`: picks a share of the cap.
# `Invest`   — `WealthChangeStage` on `:wealth`: `n ↦ [(R_k−R)·share·φ̄ + R]·n`.
# `Forget`   — `ForgetfulSumStage` on `:lev_choice`.
# `Discount` — `TimeDiscountingStage` at `β`.
# `ExogenousExit` — survival `σ`, an exiting banker's value is its net worth.
# `Entry`    — `EntryStage`: mass `1−σ` of new bankers at `n₀`.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct GertlerKaradiParams
    β       :: Float64 = 0.99                  # household (and banker) discount factor, quarterly
    σ       :: Float64 = 0.972                 # banker survival probability
    θ       :: Float64 = 0.381                 # divertible share of assets
    spread  :: Float64 = 0.01 / 4              # R_k − R, quarterly (100bp annual)
    n₀      :: Float64 = 1.0                   # startup net worth of a new banker
    shares  :: Vector{Float64} = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]   # leverage as a share of the cap
    N_n     :: Int     = 700                   # net-worth grid points
    n_max   :: Float64 = 1e8                   # grid top, in units of n₀ (holds the Pareto tail)
end

Base.Broadcast.broadcastable(p::GertlerKaradiParams) = Ref(p)

const gertler_karadi_params = GertlerKaradiParams()


# Plain-data helpers #
#--------------------#

"Reward on the leverage-share choice `[destination, origin]`: zero up to the cap, `−Inf` above it."
leverage_reward(p = gertler_karadi_params) = reshape([s <= 1 ? 0.0 : -Inf for s in p.shares], :, 1)

"Entry distribution: mass `1−σ` of new bankers at the bottom of the grid, `n = n₀`."
function entrant_distribution(layout, p = gertler_karadi_params)
    g = zeros(layout_size(layout))
    g[1, 1, 1] = 1 - p.σ
    return g
end

"Gross return on net worth at leverage `φ`: `(R_k − R)·φ + R`."
net_worth_return(φ, env) = env.spread * φ + env.R


# Banker block #
#--------------#

"""
The GK banker block `Choose ∘ Invest ∘ Forget ∘ Discount ∘ ExogenousExit ∘ Entry` on a log net-worth
axis, with mean leverage and the share at the cap measured where the choice is live, and mean net
worth and mass at the end.
"""
function gertler_karadi_household(p = gertler_karadi_params)
    axes_base = (:wealth  => GriddedContinuous(p.n₀, p.n_max * p.n₀, p.N_n; spacing = :log),
                 :exiting => Discrete([0]))
    # The choice axis is a singleton outside `Choose … Forget`, holding the first share.
    layout = GriddedLayout(axes_base..., :lev_choice => Discrete(p.shares[1:1]))
    full   = GriddedLayout(axes_base..., :lev_choice => Discrete(p.shares))

    choose   = ArgmaxStage(layout, full; axis = :lev_choice, reward = leverage_reward(p))
    invest   = with_moments(
        WealthChangeStage(full; axis = :wealth,
            wealth_post = (; wealth, lev_choice, env) -> net_worth_return(lev_choice * env.φ̄, env) * wealth);
        mean_leverage = at_start((; lev_choice, env) -> lev_choice * env.φ̄),
        share_at_cap  = at_start((; lev_choice) -> lev_choice == 1 ? 1.0 : 0.0))
    forget   = ForgetfulSumStage(full; axis = :lev_choice)
    discount = TimeDiscountingStage(layout; β = p.β)
    exit     = ExogenousExit(layout; survival = p.σ, bequest = (; wealth) -> wealth)
    entry    = EntryStage(layout; entry = entrant_distribution(layout, p))

    banker = choose ∘ invest ∘ forget ∘ discount ∘ exit ∘ entry
    return with_moments(banker;
        mean_n   = at_end(:wealth),
        mass     = at_end(1.0),
        top_mass = at_end((; wealth) -> wealth >= p.n_max * p.n₀ ? 1.0 : 0.0))
end


# Environment #
#-------------#

"Prices and the leverage cap: riskless `R = 1/β`, the spread `R_k − R`, and the cap `φ̄`."
gertler_karadi_env(φ̄, p = gertler_karadi_params) = (; R = 1 / p.β, spread = p.spread, φ̄)

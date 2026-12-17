##############################################################
# Rogerson (1988) — indivisible labor and employment lotteries #
##############################################################

# Each member of a large family either works a fixed shift n̄ or does not work. The family trades
# employment lotteries under complete markets: it chooses the probability θ that a member works,
# and insurance pays every member the same consumption whatever the lottery's outcome. The family's
# problem is then
#
#     max  u(c) − B·θ   s.t.  c + a′ = (1 + r)·a + w·n̄·θ + T,
#
# utility linear in employment, with B = v(n̄) the disutility of a shift. The lottery convexifies
# the indivisibility: employment is any share in [0, 1], and with no curvature in hours the
# intertemporal (Frisch) elasticity of aggregate labor supply is infinite.
#
#   ChooseEmployment ∘ Budget ∘ ConsumptionSavings
#
# `ChooseEmployment` picks θ on a grid of employment rates, its reward −B·θ; `Budget` pays the
# insured labor income w·n̄·θ to every member. Prices are exogenous (partial equilibrium).

using HouseholdStages


# Parameters #
#------------#

@kwdef struct RogersonParams
    β     :: Float64 = 0.96
    r     :: Float64 = 0.02                        # below 1/β − 1, so the family runs its assets down
    w     :: Float64 = 1.0
    T     :: Float64 = 0.0                         # nonlabor income per member
    n̄     :: Float64 = 1.0                         # the indivisible shift
    B     :: Float64 = 2.0                         # disutility of a shift, v(n̄)
    θ_grid :: Vector{Float64} = collect(range(0.0, 1.0; length = 41))   # employment rates on offer
    N_w   :: Int     = 40
    w_max :: Float64 = 5.0
end

Base.Broadcast.broadcastable(p::RogersonParams) = Ref(p)

const rogerson_params = RogersonParams()

"A copy of `p` with the fields in `changes` replaced."
reparam(p::RogersonParams; changes...) =
    RogersonParams(; (k => getfield(p, k) for k in fieldnames(RogersonParams))..., changes...)


# Household block #
#-----------------#

"""
The family block. Moments: the employment rate, consumption per member (read at the savings
choice) and mean wealth.
"""
function rogerson_household(p = rogerson_params)
    n_θ    = length(p.θ_grid)
    layout = GriddedLayout(
        :wealth     => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :employment => Discrete(p.θ_grid),
    )

    choose  = ArgmaxStage(layout; axis = :employment,
        reward = repeat(-p.B .* p.θ_grid, 1, n_θ))                    # −B·θ′, the same from every origin
    budget  = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, employment, env) ->
            (1 + env.r) * wealth + env.w * p.n̄ * employment + env.T)
    savings = with_moments(
        ConsumptionSavingsStage(layout; β = p.β, axis = :wealth, utility = (; c) -> log(c));
        consumption = at_start(consumption()))

    hh = choose ∘ budget ∘ savings
    return moments_at_end(hh; employment_rate = :employment, mean_wealth = :wealth)
end

"Exogenous env: the return, the wage and nonlabor income."
rogerson_env(p = rogerson_params) = (; p.r, p.w, p.T)

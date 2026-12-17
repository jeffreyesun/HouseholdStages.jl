###########################################################################
# Roy (1951) — occupational choice by comparative advantage                #
###########################################################################

# Each worker has a skill in fishing and a skill in hunting, jointly log-normal, and
# takes the occupation that pays its skills best: earnings π_k·s_k in occupation k at
# the price π_k of a unit of that skill. There are no switching costs, no saving and
# no future: every period a fresh cohort draws its skills and chooses, so the
# stationary population is the skill distribution sorted by comparative advantage, and
# each occupation's earnings reflect who selects into it. The within-period problem, in
# time order:
#
#     DrawFishing ∘ DrawHunting ∘ Choose ∘ Earn ∘ NoFuture
#
#   DrawFishing — `MarkovStage` on `:s_fish`: a fresh draw of the fishing skill from its
#                 marginal, whatever the previous worker's.
#   DrawHunting — `MarkovStage` on `:s_hunt`: a draw of the hunting skill from its
#                 distribution conditional on the fishing skill just drawn.
#   Choose      — `ArgmaxStage` on `:occupation`: the occupation with the higher earnings.
#   Earn        — `UtilityStage`: earnings π_k·s_k, prices read from `env`.
#   NoFuture    — `TimeDiscountingStage(0)`: the choice is one-period.
#
# Skill prices clear the markets for the two skills in general equilibrium; here they
# are the caller's, and the driver varies the fishing price.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct RoyParams
    σ_fish :: Float64 = 0.6        # s.d. of log fishing skill
    σ_hunt :: Float64 = 0.3        # s.d. of log hunting skill
    ρ      :: Float64 = 0.8        # correlation of the log skills
    n      :: Int     = 61         # grid points per log skill, over ±3 s.d.
    occupations :: Vector{Symbol} = [:fishing, :hunting]
    π      :: Vector{Float64} = [1.0, 1.0]   # skill prices
end

Base.Broadcast.broadcastable(p::RoyParams) = Ref(p)

const roy_params = RoyParams()


# Skill distribution (plain data) #
#---------------------------------#

"The log-skill grid of an occupation with log-skill s.d. `σ`."
log_skill_grid(σ, p = roy_params) = collect(range(-3σ, 3σ; length = p.n))

"Normal weights on `grid` at mean `μ` and s.d. `s`, normalised to sum to one."
normal_weights(grid, μ, s) = (w = exp.(-((grid .- μ) ./ s) .^ 2 ./ 2); w ./ sum(w))

"""
The skill draws as transitions `[to, from]`: every column of `fish` is the marginal of the fishing
skill; `hunt(s_fish)` has every column the hunting skill's distribution given `s_fish`.
"""
function skill_draws(p = roy_params)
    g_fish, g_hunt = log_skill_grid(p.σ_fish, p), log_skill_grid(p.σ_hunt, p)
    fish = repeat(normal_weights(g_fish, 0.0, p.σ_fish), 1, p.n)
    hunt(s_fish) = repeat(normal_weights(g_hunt, p.ρ * p.σ_hunt / p.σ_fish * log(s_fish),
                                         p.σ_hunt * sqrt(1 - p.ρ^2)), 1, p.n)
    return (; fish, hunt)
end


# Household chain assembly #
#--------------------------#

"""
Build the Roy worker block `DrawFishing ∘ DrawHunting ∘ Choose ∘ Earn ∘ NoFuture` over
`(s_fish, s_hunt, occupation)`, with occupation shares, the log skills of each occupation's
workers and of everyone, and log earnings attached after the choice.
"""
function roy_household(p = roy_params)
    layout = GriddedLayout(
        :s_fish     => Discrete(exp.(log_skill_grid(p.σ_fish, p))),
        :s_hunt     => Discrete(exp.(log_skill_grid(p.σ_hunt, p))),
        :occupation => Discrete(p.occupations),
    )
    draws = skill_draws(p)
    earnings(occupation, s_fish, s_hunt, π) = occupation == :fishing ? π[1] * s_fish : π[2] * s_hunt

    draw_fish = MarkovStage(layout; axis = :s_fish, transition_matrix = draws.fish)
    draw_hunt = MarkovStage(layout; axis = :s_hunt, transition_matrix = (; s_fish) -> draws.hunt(s_fish))
    choose    = ArgmaxStage(layout; axis = :occupation, reward = zeros(2, 2))
    earn      = UtilityStage(layout;
        utility = (; occupation, s_fish, s_hunt, env) -> earnings(occupation, s_fish, s_hunt, env.π),
    )
    no_future = TimeDiscountingStage(layout; β = 0.0)

    fishing(f) = (; occupation, s_fish, s_hunt) -> occupation == :fishing ? f(s_fish, s_hunt) : 0.0
    hunting(f) = (; occupation, s_fish, s_hunt) -> occupation == :hunting ? f(s_fish, s_hunt) : 0.0
    earn = moments_at_end(earn;
        share_fish       = fishing((sf, sh) -> 1.0),
        logskill_fish_F  = fishing((sf, sh) -> log(sf)),     # fishing skill of fishers
        logskill_hunt_H  = hunting((sf, sh) -> log(sh)),     # hunting skill of hunters
        logskill_fish    = (; s_fish) -> log(s_fish),        # everyone's fishing skill
        logskill_hunt    = (; s_hunt) -> log(s_hunt),        # everyone's hunting skill
        logearn_F        = (; occupation, s_fish, s_hunt, env) ->
            occupation == :fishing ? log(earnings(occupation, s_fish, s_hunt, env.π)) : 0.0,
        logearn_H        = (; occupation, s_fish, s_hunt, env) ->
            occupation == :hunting ? log(earnings(occupation, s_fish, s_hunt, env.π)) : 0.0,
    )

    return draw_fish ∘ draw_hunt ∘ choose ∘ earn ∘ no_future
end


# Env builder (plain function) #
#------------------------------#

"The env consumed by the chain: the skill prices."
roy_env(π) = (; π)

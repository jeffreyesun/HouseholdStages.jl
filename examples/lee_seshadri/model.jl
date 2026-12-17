######################################################################
# Lee and Seshadri (2019) — multi-stage child human capital, dynasty  #
######################################################################
#
# A parent with human capital `hp` raises a child whose skill `hc` is built over J childhood stages.
# In stage j the parent spends `i` on the child and consumes the rest of its earnings `w·hp`; the
# child's skill moves by the stage-j technology
#
#     hc' = A_j · hc^{φ_j} · i^{γ_j},
#
# so the skill reached in one stage raises the productivity of investment in the next (dynamic
# complementarity). After the last stage the grown child becomes the next parent and a newborn
# arrives with a skill drawn from a fixed distribution. One period of the block is one generation;
# the parent is altruistic and values the dynasty's continuation at `α`.
#
# The household block is a chain of J investment stages, each its own `ArgmaxStage` on `:hc` with its
# own technology, followed by the generational handoff:
#
#     Invest_1 ∘ Discount ∘ Invest_2 ∘ Discount ∘ … ∘ Invest_J ∘ GrowUp ∘ Birth ∘ Altruism
#
# `Invest_j` — `ArgmaxStage(:hc)`, reward `log(w·hp − i_j(hc, hc'))` with `i_j` the investment that
#              moves the child from `hc` to `hc'`; the reward reads the parent's `hp` beside the pair.
# `Discount` — `TimeDiscountingStage(β)` between childhood stages.
# `GrowUp`   — `MarkovStage(:hp)` sending every cell to the parent level equal to the child's skill.
# `Birth`    — `MarkovStage(:hc)` drawing the newborn's skill from `G`, whatever came before.
# `Altruism` — `TimeDiscountingStage(α)` on the next generation's value.
#
# Prices (the wage) are fixed: partial equilibrium.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct LeeSeshadriParams
    w      :: Float64 = 1.0                              # earnings per unit of parental human capital
    β      :: Float64 = 0.80                             # discount factor between childhood stages
    α      :: Float64 = 0.60                             # altruism toward the next generation
    A      :: NTuple{4, Float64} = (1.60, 1.50, 1.40, 1.30)   # stage TFP
    φ      :: NTuple{4, Float64} = (0.70, 0.80, 0.85, 0.90)   # self-productivity of skill
    γ      :: NTuple{4, Float64} = (0.30, 0.25, 0.20, 0.15)   # productivity of investment
    G_μ    :: Float64 = 0.0                              # newborn log skill: mean
    G_σ    :: Float64 = 0.40                             # newborn log skill: dispersion
    N_h    :: Int     = 50                               # log-spaced skill grid (parent and child)
    h_min  :: Float64 = 0.10
    h_max  :: Float64 = 5.0
end

Base.Broadcast.broadcastable(p::LeeSeshadriParams) = Ref(p)

const lee_seshadri_params = LeeSeshadriParams()

n_stages(p = lee_seshadri_params) = length(p.A)


# Grids and transitions as plain data #
#-------------------------------------#

"Log-spaced skill grid, shared by the parent and the child axes."
skill_grid(p = lee_seshadri_params) = exp.(range(log(p.h_min), log(p.h_max); length = p.N_h))

"Newborn skill distribution `G`: a log-normal density sampled on the grid, normalised."
function newborn_distribution(p = lee_seshadri_params)
    g = skill_grid(p)
    dens = @. exp(-(log(g) - p.G_μ)^2 / (2 * p.G_σ^2))
    return dens ./ sum(dens)
end

"Investment that moves a child from `h` to `h′` in stage `j`, inverting `h′ = A·h^φ·i^γ`."
investment(j, h, h′, p = lee_seshadri_params) = (h′ / (p.A[j] * h^p.φ[j]))^(1 / p.γ[j])

"Parent's log utility of consuming earnings `w·hp` less investment; ruled out when nothing is left."
function stage_reward(j, before, after, hp, p = lee_seshadri_params)
    c = p.w * hp - investment(j, before, after, p)
    return c > 0 ? log(c) : -Inf
end

"Column-stochastic matrix `K[to, from]` sending every level of an axis to grid level `k`."
point_mass(k, n) = [to == k ? 1.0 : 0.0 for to in 1:n, from in 1:n]


# Household block #
#-----------------#

"""
Build the Lee–Seshadri dynasty block: J `ArgmaxStage(:hc)` investment stages separated by
`TimeDiscountingStage(β)`, then `MarkovStage(:hp)` (the child grows up), `MarkovStage(:hc)` (a
newborn arrives) and `TimeDiscountingStage(α)`. Each investment stage reports mean spending by
parental skill; the last reports the joint distribution of parent and grown child.
"""
function lee_seshadri_household(p = lee_seshadri_params)
    grid   = skill_grid(p)
    layout = GriddedLayout(:hp => Discrete(grid), :hc => Discrete(grid))
    J      = n_stages(p)

    spend(j)  = at_start((; hc, cell) -> investment(j, hc, grid[cell.destinations], p); by = :hp)
    invest(j) = with_moments(
        ArgmaxStage(layout; axis = :hc,
                    reward = (; before, after, hp) -> stage_reward(j, before, after, hp, p));
        (Symbol(:spend_, j) => spend(j),)...)
    stage(j)  = j < J ? invest(j) ∘ TimeDiscountingStage(layout; β = p.β) :
                        with_moments(invest(J); joint = at_end((; hp) -> 1.0; by = (:hp, :hc)))

    childhood = foldr(∘, map(stage, 1:J))
    grow_up   = MarkovStage(layout; axis = :hp,
                            transition_matrix = (; hc) -> point_mass(searchsortedfirst(grid, hc), p.N_h))
    birth     = MarkovStage(layout; axis = :hc, transition_matrix = repeat(newborn_distribution(p), 1, p.N_h))
    altruism  = TimeDiscountingStage(layout; β = p.α)

    hh = childhood ∘ grow_up ∘ birth ∘ altruism
    return with_moments(hh;
        parents = at_start((; hp) -> 1.0; by = :hp),
        mean_hp = at_start(:hp))
end

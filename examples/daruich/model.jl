##############################################################
# Daruich (2022) — early childhood investment and public programs #
##############################################################

# A parent enters adulthood with wealth `b` and human capital `h`, earns `w·h` net of a labor tax
# `τ`, invests `I` in its young child's skills, and then consumes and leaves a bequest. It cannot
# borrow: investment is paid from cash on hand and wealth stays non-negative. A public
# early-childhood program of size `g` reaches every child and raises the return to the parent's own
# investment, so the child's human capital is
#
#     h' = A · h^ψ · (θ0 + I)^ρ · (1 + g)^κ · luck.
#
# The program is paid for by the labor tax; the caller sets `τ` so that `τ·w·E[h] = g`. The child
# is the next generation, so the dynasty is one stationary problem. Time order, `∘` running the left
# stage first:
#
#   Earn ∘ Choose ∘ Pay ∘ Grow ∘ Forget ∘ Luck ∘ Bequeath

using HouseholdStages


# Parameters #
#------------#

@kwdef struct DaruichParams
    σ     :: Float64 = 1.5                 # CRRA of parental consumption
    α     :: Float64 = 0.6                 # altruism toward the child's generation
    r     :: Float64 = 0.5                 # return on wealth per generation
    w     :: Float64 = 1.0                 # earnings per unit of human capital
    p_I   :: Float64 = 1.0                 # price of early investment
    A     :: Float64 = 2.0                 # skill technology scale
    ψ     :: Float64 = 0.3                 # parental human capital in the technology
    ρ     :: Float64 = 0.5                 # returns to investment
    θ0    :: Float64 = 0.05                # investment every child gets at home
    κ     :: Float64 = 0.5                 # elasticity of child skill to the public program
    g     :: Float64 = 0.0                 # public early-childhood program per child
    luck  :: Float64 = 0.3                 # probability of each one-node luck shock to h'
    N_I   :: Int     = 16
    I_max :: Float64 = 1.5
    N_b   :: Int     = 30
    b_max :: Float64 = 15.0
    N_h   :: Int     = 20
    h_min :: Float64 = 0.2
    h_max :: Float64 = 6.0
end

Base.Broadcast.broadcastable(p::DaruichParams) = Ref(p)

const daruich_params = DaruichParams()

"The investment levels a parent can choose, evenly spaced on `[0, I_max]`."
investment_grid(p::DaruichParams) = collect(range(0.0, p.I_max; length = p.N_I))
"The log-spaced human-capital grid on `[h_min, h_max]`."
skill_grid(p::DaruichParams)      = exp.(collect(range(log(p.h_min), log(p.h_max); length = p.N_h)))
"The log-spaced wealth axis on `[0, b_max]`."
wealth_axis(p::DaruichParams)     = GriddedContinuous(0.0, p.b_max, p.N_b; spacing = :log)

"The child's human capital before luck, from parental human capital `h`, investment `I` and the program `g`."
child_skill(I, h, g, p) = p.A * h^p.ψ * (p.θ0 + I)^p.ρ * (1 + g)^p.κ

"Luck on the log-spaced `:h` grid, `K[to, from]`: one node down or up, each with probability `luck`."
function luck_matrix(N, luck)
    K = zeros(N, N)
    for from in 1:N
        K[max(from - 1, 1), from] += luck
        K[min(from + 1, N), from] += luck
        K[from, from]             += 1 - 2luck
    end
    return K
end

"The expected post-luck skill from a pre-luck value `x`: `x` split over the two bracketing `hgrid` nodes, each spread by the luck lottery `lottery` (each node's expected post-luck skill)."
function expected_luck_skill(x, hgrid, lottery)
    n = length(hgrid)
    x <= hgrid[1] && return lottery[1]
    x >= hgrid[n] && return lottery[n]
    hi = searchsortedfirst(hgrid, x)
    w  = (x - hgrid[hi - 1]) / (hgrid[hi] - hgrid[hi - 1])
    return (1 - w) * lottery[hi - 1] + w * lottery[hi]
end


# Household block #
#-----------------#

"""
The Daruich dynasty: after-tax earnings, the early investment choice on an auxiliary axis and its
payment, the child's skill from private and public investment, luck, and the consumption-bequest
choice. Moments: the tax base and private investment where they arise, the expected post-luck
child skill by parental human capital and the parental mass on `grow`, mean wealth and human
capital at the end.
"""
function daruich_household(p = daruich_params)
    Igrid, hgrid = investment_grid(p), skill_grid(p)
    lottery = luck_matrix(p.N_h, p.luck)' * hgrid       # expected post-luck skill from each grid node
    base = (:wealth => wealth_axis(p), :h => GriddedContinuous(hgrid))
    L0   = GriddedLayout(base..., :ie => Discrete([1]))
    L1   = GriddedLayout(base..., :ie => Discrete(collect(1:p.N_I)))

    earn   = IncomeStage(L0; axis = :wealth,
        wealth_post = (; wealth, h, env) -> (1 + env.r) * wealth + (1 - env.τ) * env.w * h)
    earn   = with_moments(earn; earnings = at_start((; h, env) -> env.w * h))
    choose = ArgmaxStage(L0, L1; axis = :ie,
        reward = (; wealth) -> [p.p_I * I <= wealth ? 0.0 : -Inf for I in Igrid, _ in 1:1])
    pay    = WealthChangeStage(L1; axis = :wealth, wealth_post = (; wealth, ie) -> wealth - p.p_I * Igrid[ie])
    grow   = WealthChangeStage(L1; axis = :h,
        wealth_post = (; ie, h, env) -> child_skill(Igrid[ie], h, env.g, p))
    grow   = with_moments(grow;
        private_investment = at_start((; ie) -> Igrid[ie]),
        Eh_child           = at_start((; h_next) -> expected_luck_skill(h_next, hgrid, lottery); by = :h),
        h_mass             = at_start(1.0; by = :h))
    forget = ForgetfulSumStage(L1; axis = :ie)
    luck   = MarkovStage(L0; axis = :h, transition_matrix = luck_matrix(p.N_h, p.luck))
    bequeath = ConsumptionSavingsStage(L0; β = p.α, axis = :wealth,
        utility = (; c) -> u_crra(c, Val(p.σ)))

    hh = earn ∘ choose ∘ pay ∘ grow ∘ forget ∘ luck ∘ bequeath
    return moments_at_end(hh; mean_wealth = :wealth, mean_h = :h)
end

daruich_env(τ, p = daruich_params) = (; p.r, p.w, p.g, τ)

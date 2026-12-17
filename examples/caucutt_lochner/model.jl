#####################################################################
# Caucutt and Lochner (2020) — early and late childhood investment    #
#####################################################################

# A parent lives two periods while its child grows up. It enters early childhood with wealth `b`
# and human capital `h`, earns `w·h`, invests `I_e` in the young child and saves; in late childhood
# it earns again, invests `I_l`, consumes, and leaves a bequest. Neither period allows borrowing:
# investment is paid from cash on hand, and wealth stays non-negative. The child's human capital
# is a CES aggregate of the two investments,
#
#     h' = A · h^ψ · (γ·I_e^φ + (1−γ)·I_l^φ)^(ρ/φ) · luck,
#
# with `φ < ρ`, so the two investments are dynamic complements: early investment raises the return
# to late investment. The child is the next generation, so the dynasty is one stationary problem.
# Time order, `∘` running the left stage first:
#
#   EarnEarly ∘ ChooseEarly ∘ PayEarly ∘ SaveEarly ∘ EarnLate ∘ ChooseLate ∘ PayLate
#             ∘ GrowChild ∘ ForgetEarly ∘ ForgetLate ∘ Luck ∘ Bequeath

using HouseholdStages


# Parameters #
#------------#

@kwdef struct CaucuttLochnerParams
    σ     :: Float64 = 1.5                  # CRRA of parental consumption
    β     :: Float64 = 0.6                  # discount between early and late childhood
    α     :: Float64 = 0.6                  # altruism toward the child's generation
    r     :: Float64 = 0.6                  # return on wealth per period
    w     :: Float64 = 1.0                  # earnings per unit of human capital
    p_e   :: Float64 = 1.0                  # price of early investment
    p_l   :: Float64 = 1.0                  # price of late investment
    A     :: Float64 = 3.0                  # skill technology scale
    ψ     :: Float64 = 0.2                  # parental human capital in the technology
    ρ     :: Float64 = 0.5                  # returns to the investment aggregate
    φ     :: Float64 = -0.5                 # CES exponent; φ < ρ makes the investments complements
    γ     :: Float64 = 0.5                  # weight on early investment
    luck  :: Float64 = 0.3                  # probability of each one-node luck shock to h'
    N_I   :: Int     = 15                   # investment levels
    I_min :: Float64 = 0.02
    I_max :: Float64 = 3.0
    N_b   :: Int     = 30
    b_max :: Float64 = 15.0
    N_h   :: Int     = 16
    h_min :: Float64 = 0.3
    h_max :: Float64 = 6.0
end

Base.Broadcast.broadcastable(p::CaucuttLochnerParams) = Ref(p)

const caucutt_lochner_params = CaucuttLochnerParams()

investment_grid(p::CaucuttLochnerParams) = collect(range(p.I_min, p.I_max; length = p.N_I))
skill_grid(p::CaucuttLochnerParams)      = exp.(collect(range(log(p.h_min), log(p.h_max); length = p.N_h)))

"The child's human capital from the two investments and parental human capital."
child_skill(I_e, I_l, h, p) = p.A * h^p.ψ * (p.γ * I_e^p.φ + (1 - p.γ) * I_l^p.φ)^(p.ρ / p.φ)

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

"The gate on an investment choice: levels whose price exceeds cash on hand are ruled out."
affordable(wealth, price, Igrid) = [price * I <= wealth ? 0.0 : -Inf for I in Igrid, _ in 1:1]


# Household block #
#-----------------#

"""
The Caucutt–Lochner dynasty: two childhood periods, each with income, an investment choice on its
own auxiliary axis and its payment, a saving choice between them, the child's skill from both
investments, luck, and the final consumption-bequest choice. Moments: the investments and their
products and the share at the top investment level where the child's skill is formed, mean wealth and human capital at the end.
"""
function caucutt_lochner_household(p = caucutt_lochner_params)
    Igrid, hgrid = investment_grid(p), skill_grid(p)
    base = (:wealth => GriddedContinuous(0.0, p.b_max, p.N_b; spacing = :log),
            :h      => GriddedContinuous(hgrid))
    L0 = GriddedLayout(base..., :ie => Discrete([1]),            :il => Discrete([1]))
    L1 = GriddedLayout(base..., :ie => Discrete(collect(1:p.N_I)), :il => Discrete([1]))
    L2 = GriddedLayout(base..., :ie => Discrete(collect(1:p.N_I)), :il => Discrete(collect(1:p.N_I)))
    L3 = GriddedLayout(base..., :ie => Discrete([1]),            :il => Discrete(collect(1:p.N_I)))
    u  = (; c) -> u_crra(c, Val(p.σ))

    earn_early   = IncomeStage(L0; axis = :wealth, income_axis = :h)
    choose_early = ArgmaxStage(L0, L1; axis = :ie, reward = (; wealth) -> affordable(wealth, p.p_e, Igrid))
    pay_early    = WealthChangeStage(L1; axis = :wealth, wealth_post = (; wealth, ie) -> wealth - p.p_e * Igrid[ie])
    save_early   = ConsumptionSavingsStage(L1; β = p.β, axis = :wealth, utility = u)
    earn_late    = IncomeStage(L1; axis = :wealth, income_axis = :h)
    choose_late  = ArgmaxStage(L1, L2; axis = :il, reward = (; wealth) -> affordable(wealth, p.p_l, Igrid))
    pay_late     = WealthChangeStage(L2; axis = :wealth, wealth_post = (; wealth, il) -> wealth - p.p_l * Igrid[il])
    grow_child   = WealthChangeStage(L2; axis = :h,
        wealth_post = (; ie, il, h) -> child_skill(Igrid[ie], Igrid[il], h, p))
    grow_child   = with_moments(grow_child;
        mean_Ie   = at_start((; ie) -> Igrid[ie]),
        mean_Il   = at_start((; il) -> Igrid[il]),
        mean_Ie2  = at_start((; ie) -> Igrid[ie]^2),
        mean_Il2  = at_start((; il) -> Igrid[il]^2),
        mean_IeIl = at_start((; ie, il) -> Igrid[ie] * Igrid[il]),
        top_I     = at_start((; ie, il) -> Float64(ie == p.N_I || il == p.N_I)))
    forget_early = ForgetfulSumStage(L2; axis = :ie)
    forget_late  = ForgetfulSumStage(L3; axis = :il)
    luck         = MarkovStage(L0; axis = :h, transition_matrix = luck_matrix(p.N_h, p.luck))
    bequeath     = ConsumptionSavingsStage(L0; β = p.α, axis = :wealth, utility = u)

    hh = earn_early ∘ choose_early ∘ pay_early ∘ save_early ∘ earn_late ∘ choose_late ∘ pay_late ∘
         grow_child ∘ forget_early ∘ forget_late ∘ luck ∘ bequeath
    return moments_at_end(hh; mean_wealth = :wealth, mean_h = :h)
end

caucutt_lochner_env(p = caucutt_lochner_params) = (; p.r, p.w)

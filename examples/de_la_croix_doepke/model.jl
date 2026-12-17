##################################################################
# de la Croix and Doepke (2003) — fertility, education, inequality #
##################################################################

# An adult with human capital `h` earns `w·h` over the time not spent raising children. It chooses
# the number of children `n`, each costing a share `φ` of its time, and the schooling `e` of each,
# bought at the teacher wage `w·h̄`. It values its children through a warm glow over their number
# and their human capital:
#
#     max_{n, e}  ln c + γ·ln(n·h'),     c = w·h·(1 − φn) − n·e·w·h̄,     h' = B·(θ + e)^η · h^τ.
#
# Because the time cost of a child rises with the parent's wage while schooling is priced at the
# average wage, poorer parents have more children and school them less. A generation is one
# period. Time order, `∘` running the left stage first:
#
#   ChooseN ∘ ChooseE ∘ Enjoy ∘ Breed ∘ Grow ∘ ForgetN ∘ ForgetE ∘ Luck
#
# `Enjoy` adds the parent's utility; `Breed` passes no continuation back (the warm glow is the
# parent's whole valuation of its children) and scales the mass by births `n / n̄`. The mean number
# of children `n̄` reaches the block through `env.nbar`, iterated across generations by the caller.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct DelaCroixDoepkeParams
    γ     :: Float64 = 0.3                 # weight on children
    φ     :: Float64 = 0.1                 # time cost per child
    θ     :: Float64 = 0.05                # human capital without schooling
    η     :: Float64 = 0.5                 # elasticity of child human capital to schooling
    τ     :: Float64 = 0.3                 # elasticity of child human capital to parental h
    B     :: Float64 = 4.5                 # scale of the human-capital technology
    w     :: Float64 = 1.0                 # wage per unit of human capital
    hbar  :: Float64 = 1.0                 # average human capital, the teachers' (fixed)
    luck  :: Float64 = 0.3                 # probability of each one-node luck shock to h'
    N_n   :: Int     = 26
    n_min :: Float64 = 0.5
    n_max :: Float64 = 3.0
    N_e   :: Int     = 31
    e_max :: Float64 = 0.75
    N_h   :: Int     = 25
    h_min :: Float64 = 0.2
    h_max :: Float64 = 8.0
end

Base.Broadcast.broadcastable(p::DelaCroixDoepkeParams) = Ref(p)

const dlcd_params = DelaCroixDoepkeParams()

fertility_grid(p::DelaCroixDoepkeParams) = collect(range(p.n_min, p.n_max; length = p.N_n))
schooling_grid(p::DelaCroixDoepkeParams) = collect(range(0.0, p.e_max; length = p.N_e))
skill_grid(p::DelaCroixDoepkeParams)     = exp.(collect(range(log(p.h_min), log(p.h_max); length = p.N_h)))

child_skill(e, h, p) = p.B * (p.θ + e)^p.η * h^p.τ

"The parent's utility at `(h, n, e)`; `−Inf` where consumption is not positive."
function parent_utility(h, n, e, p)
    c = p.w * h * (1 - p.φ * n) - n * e * p.w * p.hbar
    return c > 0 ? log(c) + p.γ * log(n * child_skill(e, h, p)) : -Inf
end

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


# Household block #
#-----------------#

"""
The de la Croix–Doepke generation: choose the number of children and their schooling on two
auxiliary axes, take the parent's utility, scale the mass by births, form the children's human
capital, collapse the axes, apply luck. Moments: births per adult, mean schooling, E[n·h] and the
parents' mean human capital where they are chosen, mean human capital and the mass at the end.
Policies: the chosen fertility index and the schooling level on their choice leaves.
"""
function dlcd_household(p = dlcd_params)
    ngrid, egrid, hgrid = fertility_grid(p), schooling_grid(p), skill_grid(p)
    h  = :h => GriddedContinuous(hgrid)
    L0 = GriddedLayout(h, :n => Discrete([1]),               :e => Discrete([1]))
    L1 = GriddedLayout(h, :n => Discrete(collect(1:p.N_n)), :e => Discrete([1]))
    L2 = GriddedLayout(h, :n => Discrete(collect(1:p.N_n)), :e => Discrete(collect(1:p.N_e)))
    L3 = GriddedLayout(h, :n => Discrete([1]),               :e => Discrete(collect(1:p.N_e)))

    choose_n = ArgmaxStage(L0, L1; axis = :n, reward = zeros(p.N_n, 1))
    choose_n = with_moments(choose_n; n_index = policy((; n_next) -> n_next))
    choose_e = ArgmaxStage(L1, L2; axis = :e, reward = zeros(p.N_e, 1))
    choose_e = with_moments(choose_e; e_level = policy((; e_next) -> egrid[e_next]))
    enjoy    = UtilityStage(L2; utility = (; h, n, e) -> parent_utility(h, ngrid[n], egrid[e], p))
    breed    = PointwiseScaleStage(L2; backward = 0.0, forward = (; n, env) -> ngrid[n] / env.nbar)
    breed    = with_moments(breed;
        births        = at_start((; n) -> ngrid[n]),
        schooling     = at_start((; n, e) -> ngrid[n] * egrid[e]),
        nh            = at_start((; n, h) -> ngrid[n] * h),
        mean_h_parent = at_start((; h) -> h))
    grow     = WealthChangeStage(L2; axis = :h, wealth_post = (; h, e) -> child_skill(egrid[e], h, p))
    forget_n = ForgetfulSumStage(L2; axis = :n)
    forget_e = ForgetfulSumStage(L3; axis = :e)
    luck     = MarkovStage(L0; axis = :h, transition_matrix = luck_matrix(p.N_h, p.luck))

    hh = choose_n ∘ choose_e ∘ enjoy ∘ breed ∘ grow ∘ forget_n ∘ forget_e ∘ luck
    return with_moments(hh;
        mean_h   = at_end(:h),
        mass_out = at_end(1.0))
end

dlcd_env(nbar) = (; nbar)

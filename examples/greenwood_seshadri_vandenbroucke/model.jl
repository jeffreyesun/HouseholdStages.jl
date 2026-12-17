######################################################################
# Greenwood, Seshadri and Vandenbroucke (2005) — the baby boom and bust #
######################################################################

# An adult of productivity `z` earns `w·z` over the time not spent raising children and receives a
# non-labor income `y0`. It chooses the number of children `n`, each taking a share `τ` of its time,
# and values them through its own utility:
#
#     max_n  ln c + ψ·ln n,     c = w·z·(1 − τn) + y0,     so  n = ψ/(1+ψ) · (1 + y0/(w·z)) / τ.
#
# Rising wages raise the opportunity cost of a child against the non-labor income, so fertility
# falls along the wage trend and is lower for the more productive; household technology that lowers
# the time cost `τ` raises it. A generation is one period; children inherit productivity by a
# Markov chain. Time order, `∘` running the left stage first:
#
#   ChooseN ∘ Enjoy ∘ Breed ∘ Forget ∘ Inherit
#
# `Breed` passes no continuation back and scales the mass by births `n / n̄`. The wage `w`, the time
# cost `τ` and `n̄` reach the block through `env`; the falling cost of children is the caller's path.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct GSVParams
    ψ      :: Float64 = 0.125                # weight on children
    y0     :: Float64 = 3.0                  # non-labor income
    z_grid :: Vector{Float64} = [0.5, 1.0, 2.0]
    ρ_z    :: Float64 = 0.6                  # probability a child keeps its parent's productivity
    N_n    :: Int     = 41
    n_min  :: Float64 = 0.25
    n_max  :: Float64 = 4.25
end

Base.Broadcast.broadcastable(p::GSVParams) = Ref(p)

const gsv_params = GSVParams()

fertility_grid(p::GSVParams) = collect(range(p.n_min, p.n_max; length = p.N_n))

"Inheritance of productivity `K[to, from]`: keep the parent's level with probability `ρ_z`, else draw uniformly."
function inheritance_matrix(p::GSVParams)
    N = length(p.z_grid)
    return [(to == from ? p.ρ_z : 0.0) + (1 - p.ρ_z) / N for to in 1:N, from in 1:N]
end

"The parent's utility at `(z, n)`; `−Inf` where consumption is not positive."
function parent_utility(z, n, w, τ, p)
    c = w * z * (1 - τ * n) + p.y0
    return c > 0 ? log(c) + p.ψ * log(n) : -Inf
end

"Fertility from the first-order condition, `ψ/(1+ψ)·(1 + y0/(w·z))/τ`."
fertility_closed_form(z, w, τ, p) = p.ψ / (1 + p.ψ) * (1 + p.y0 / (w * z)) / τ


# Household block #
#-----------------#

"""
The GSV generation: choose the number of children on an auxiliary axis, take the parent's
utility, scale the mass by births, collapse the axis, pass productivity to the children. Moments:
births and adults where the births happen, fertility and mass by productivity at the choice, the
mass entering the block and the mass leaving it.
"""
function gsv_household(p = gsv_params)
    ngrid = fertility_grid(p)
    z     = :z => Discrete(p.z_grid)
    L0    = GriddedLayout(z, :n => Discrete([1]))
    L1    = GriddedLayout(z, :n => Discrete(collect(1:p.N_n)))

    choose_n = ArgmaxStage(L0, L1; axis = :n, reward = zeros(p.N_n, 1))
    choose_n = with_moments(choose_n;
        n_by_z    = at_end((; n) -> ngrid[n]; by = :z),
        mass_by_z = at_start(1.0; by = :z))
    enjoy    = UtilityStage(L1; utility = (; z, n, env) -> parent_utility(z, ngrid[n], env.w, env.τ, p))
    breed    = PointwiseScaleStage(L1; backward = 0.0, forward = (; n, env) -> ngrid[n] / env.nbar)
    breed    = with_moments(breed;
        births = at_start((; n) -> ngrid[n]),
        adults = at_start((; n) -> 1.0))
    forget   = ForgetfulSumStage(L1; axis = :n)
    inherit  = MarkovStage(L0; axis = :z, transition_matrix = inheritance_matrix(p))

    hh = choose_n ∘ enjoy ∘ breed ∘ forget ∘ inherit
    return with_moments(hh;
        mass_out = at_end(1.0),
        mass_in  = at_start(1.0))
end

gsv_env(w, τ, nbar = 1.0) = (; w, τ, nbar)

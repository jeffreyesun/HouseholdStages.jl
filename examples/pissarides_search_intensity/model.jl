###########################################################################
# Pissarides (2000), ch. 5 — the unemployed worker's search intensity      #
###########################################################################

# A risk-neutral worker who does not save, employed or unemployed. An unemployed worker
# chooses its search intensity s at a convex utility cost σ(s) = σ₀·s^(1+γ)/(1+γ); a unit
# of intensity finds a job with probability λ = m(s̄u, v)/(s̄u) = A·(θ/s̄)^(1−η), the hires
# of a Cobb–Douglas matching function per efficiency unit of search, θ = v/u the market
# tightness and s̄ the average intensity. The worker takes λ as given, so it finds a job
# with probability s·λ, and a job ends at rate δ. The block chooses that probability
# p = s·λ directly, at the same cost σ(p/λ). The within-period problem, in time order:
#
#     Earn ∘ Search ∘ Discount
#
#   Earn     — `UtilityStage`: the wage w when employed, the unemployment income z when not.
#   Search   — `MixingStage` on `:emp`: the unemployed choose p ∈ [0, 1], a lottery between
#              finding a job (`K_A`) and not (`K_B`), at cost σ(p/λ), λ from `env`; both
#              kernels separate the employed at δ, so their choice is degenerate (p* = 0).
#   Discount — `TimeDiscountingStage(β)`.
#
# In values, U = z − σ(s) + β·[sλ·W + (1 − sλ)·U] and W = w + β·[(1 − δ)·W + δ·U]; the
# first-order condition is σ′(s) = λ·β·(W − U). The wage, the tightness and the average
# intensity s̄ are the caller's: `steady_state.jl` sets s̄ to the intensity the worker
# chooses, and closes θ by free entry at a given wage.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct PissaridesSearchParams
    β  :: Float64 = 0.99           # discount factor
    w  :: Float64 = 1.0            # wage
    z  :: Float64 = 0.4            # unemployment income
    δ  :: Float64 = 0.05           # separation rate
    σ₀ :: Float64 = 1.0            # search-cost scale in σ(s) = σ₀·s^(1+γ)/(1+γ)
    γ  :: Float64 = 1.0            # search-cost curvature
    A  :: Float64 = 0.5            # matching efficiency in m(s̄u, v) = A·(s̄u)^η·v^(1−η)
    η  :: Float64 = 0.5            # elasticity of the matching function in search
    y  :: Float64 = 1.2            # output of a filled job (free entry only)
    κ  :: Float64 = 1.0            # cost of a vacancy (free entry only)
end

Base.Broadcast.broadcastable(p::PissaridesSearchParams) = Ref(p)

const pissarides_search_params = PissaridesSearchParams()


# The matching function and the firm side #
#-----------------------------------------#

"""
The job-finding probability per unit of search intensity, `λ = m(s̄u, v)/(s̄u) = A·(θ/s̄)^(1−η)`.
"""
finding_rate(θ, s̄, p = pissarides_search_params) = p.A * (θ / s̄)^(1 - p.η)

"""
The vacancy-filling probability `q = m(s̄u, v)/v = A·(θ/s̄)^(−η)`.
"""
filling_rate(θ, s̄, p = pissarides_search_params) = p.A * (θ / s̄)^(-p.η)

"""
The firm's value of a filled job at the wage `w`, `J = (y − w)/(1 − β(1 − δ))`.
"""
job_value(p = pissarides_search_params) = (p.y - p.w) / (1 - p.β * (1 - p.δ))

"""
The tightness per efficiency unit of search, `θ/s̄`, at which free entry holds: a vacancy
filled this period produces from the next, so `κ = q·β·J`.
"""
free_entry_ratio(p = pissarides_search_params) = (p.A * p.β * job_value(p) / p.κ)^(1 / p.η)

"""
The search-employment transitions `[to, from]` on `(:unemp, :emp)`: `find` sends the unemployed
to a job, `miss` leaves them unemployed; in both the employed separate at `δ`.
"""
search_transitions(p = pissarides_search_params) =
    (; find = [0.0 p.δ; 1.0 1 - p.δ], miss = [1.0 p.δ; 0.0 1 - p.δ])


# Household chain assembly #
#--------------------------#

"""
Build the Pissarides worker block `Earn ∘ Search ∘ Discount` over `emp`, with the unemployment
rate attached and the job-finding probability `p*` tabulated on the search leaf.
"""
function pissarides_search_household(p = pissarides_search_params)
    layout = GriddedLayout(:emp => Discrete([:unemp, :emp]))   # 1 = unemployed, 2 = employed
    K = search_transitions(p)

    earn   = UtilityStage(layout; utility = (; emp) -> emp == :emp ? p.w : p.z)
    search = with_moments(
        MixingStage(layout; axis = :emp, K_A = K.find, K_B = K.miss, cost_scale = p.σ₀,
                    cost = (prob; env) -> (prob / env.λ)^(1 + p.γ) / (1 + p.γ));   # σ(s) at s = p/λ
        p_find = policy((; cell) -> cell.θstar))
    discount = TimeDiscountingStage(layout; β = p.β)

    return moments_at_end(earn ∘ search ∘ discount;
        unemployment = (; emp) -> emp == :unemp ? 1.0 : 0.0)
end


# Env builder (plain function) #
#------------------------------#

"The env consumed by the chain: the finding rate per unit of search at tightness `θ` and average intensity `s̄`."
pissarides_search_env(θ, s̄, p = pissarides_search_params) = (; λ = finding_rate(θ, s̄, p))

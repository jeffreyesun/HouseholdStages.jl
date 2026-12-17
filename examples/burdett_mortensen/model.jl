######################################################################
# Burdett and Mortensen (1998) — the on-the-job wage ladder            #
######################################################################
#
# Workers search on and off the job. Each period an employed worker loses the job with probability
# `δ`; then every worker draws an offer with probability `λ` from the offer distribution `F`, and
# takes it if it beats what it has. With the same offer rate on and off the job the reservation
# wage of the unemployed is the benefit `b`. Workers therefore climb a wage
# ladder until a separation drops them back to unemployment. Unemployment is the bottom rung of the
# `:wage` axis, paying the benefit `b`.
#
# Household block, time order:
#
#     Flow ∘ Discount ∘ Separation ∘ Offer ∘ Choose ∘ Forget
#
# `Flow`       — `UtilityStage`: the wage, or `b` at the bottom rung (risk neutral, as in the paper).
# `Discount`   — `TimeDiscountingStage(β)`.
# `Separation` — `MarkovStage(:wage)`: an employed worker falls to the bottom rung with probability `δ`.
# `Offer`      — `MarkovStage(:offer)` growing an auxiliary axis from (none) to (none, w_1 … w_N):
#                with probability `λ` the worker holds an offer drawn from `F`.
# `Choose`     — `ArgmaxStage(:wage)`: the worker keeps its rung or moves to the offered wage.
# `Forget`     — `ForgetfulSumStage(:offer)`.
#
# The offer distribution is the caller's fixed point. Here it is the closed form of the paper's
# equilibrium with identical firms of productivity `p_y`,
#     F(w) = (1+κ)/κ · [1 − √((p_y − w)/(p_y − b))],   κ = (1−δ)λ/δ,
# supplied as plain data.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct BurdettMortensenParams
    β   :: Float64 = 0.98            # discount factor
    b   :: Float64 = 0.40            # flow income at the bottom rung (unemployed)
    p_y :: Float64 = 1.00            # productivity of every firm (sets the offer support)
    δ   :: Float64 = 0.03            # separation probability
    λ   :: Float64 = 0.25            # offer probability, on and off the job
    N_w :: Int     = 60              # number of offer wages
end

Base.Broadcast.broadcastable(p::BurdettMortensenParams) = Ref(p)

const burdett_mortensen_params = BurdettMortensenParams()


# Offer distribution and transitions as plain data #
#--------------------------------------------------#

"Job-to-job contact rate relative to separation, `κ = (1−δ)λ/δ`."
contact_ratio(p = burdett_mortensen_params) = (1 - p.δ) * p.λ / p.δ

"Equilibrium offer CDF of the homogeneous-firm Burdett–Mortensen model."
offer_cdf(w, p = burdett_mortensen_params) =
    (κ = contact_ratio(p); clamp((1 + κ) / κ * (1 - sqrt(max(p.p_y - w, 0) / (p.p_y - p.b))), 0, 1))

"Top of the offer support, where `F` reaches one."
top_wage(p = burdett_mortensen_params) = p.p_y - (p.p_y - p.b) / (1 + contact_ratio(p))^2

"Offer wages: `N_w` cell midpoints spanning the support `(b, w̄]`, and their probabilities under `F`."
function offer_grid(p = burdett_mortensen_params)
    edges = range(p.b, top_wage(p); length = p.N_w + 1)
    mids  = (edges[1:end-1] .+ edges[2:end]) ./ 2
    return (collect(mids), diff(offer_cdf.(edges, p)))
end

"The `:wage` rungs: unemployment (paying `b`) at the bottom, then the offer wages."
rungs(p = burdett_mortensen_params) = [p.b; first(offer_grid(p))]

"Separation `K[to, from]` on the rungs: every employed rung falls to the bottom with probability `δ`."
function separation_matrix(p = burdett_mortensen_params)
    n = p.N_w + 1
    K = [to == from ? (from == 1 ? 1.0 : 1 - p.δ) : 0.0 for to in 1:n, from in 1:n]
    K[1, 2:end] .= p.δ
    return K
end

"Offer draw `K[offer, none]`: no offer with probability `1−λ`, else wage `k` with probability `λ·F_k`."
offer_column(λ, F) = reshape([1 - λ; λ .* F], :, 1)

"The `:offer` coordinate of holding no offer, below every wage."
const NO_OFFER = -1.0


# Household block #
#-----------------#

"""
Build the Burdett–Mortensen worker block
`UtilityStage ∘ TimeDiscountingStage ∘ MarkovStage(:wage) ∘ MarkovStage(:offer) ∘ ArgmaxStage(:wage) ∘ ForgetfulSumStage(:offer)`,
with unemployment and the mean wage of the employed attached.
"""
function burdett_mortensen_household(p = burdett_mortensen_params)
    wages, F = offer_grid(p)
    layout = GriddedLayout(:wage => Discrete(rungs(p)), :offer => Discrete([NO_OFFER]))
    full   = GriddedLayout(:wage => Discrete(rungs(p)), :offer => Discrete([NO_OFFER; wages]))

    flow       = UtilityStage(layout; utility = (; wage) -> wage)
    discount   = TimeDiscountingStage(layout; β = p.β)
    separation = MarkovStage(layout; axis = :wage, transition_matrix = separation_matrix(p))
    offer      = MarkovStage(layout, full; axis = :offer, transition_matrix = offer_column(p.λ, F))
    choose     = ArgmaxStage(full; axis = :wage,
                             reward = (; before, after, offer) -> after == before || after == offer ? 0.0 : -Inf)
    forget     = ForgetfulSumStage(full; axis = :offer)

    hh = flow ∘ discount ∘ separation ∘ offer ∘ choose ∘ forget
    return with_moments(hh;
        unemployment     = at_start((; wage) -> wage == p.b ? 1.0 : 0.0),
        wage_bill        = at_start((; wage) -> wage == p.b ? 0.0 : wage),
        employed_by_wage = at_end((; wage) -> wage == p.b ? 0.0 : 1.0; by = :wage))
end

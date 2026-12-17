######################################################################
# Guvenen–Kuruşçu (2010) — human capital with permanent ability types  #
######################################################################

# The Guvenen–Kuruşçu (2010) "Understanding the Evolution of the U.S. Wage
# Distribution" model: a Ben-Porath human-capital life cycle in which households
# differ in a PERMANENT ability type. The household block PER TYPE is exactly
# `examples/human_capital`'s single library composition — an `ArgmaxStage` over the
# Ben-Porath pairwise reward with a `TimeDiscountingStage` — with NO bespoke
# household stage. The whole point of this Part-3 example:
#
#     block(type k) = ArgmaxStage(:h) ∘ TimeDiscountingStage
#     Population    = product(block(1), …, block(n); axis = :type)
#
# The chain is a direct sum over ability types of the single Ben-Porath block.
# Each type runs the SAME stage; what differs across types is the ability path
# `a(t)` threaded through `env` (and, with it, the skill-price interaction).
# Higher-ability types face a lower effort cost of producing human capital, so
# they invest more and reach higher human capital — the paper's headline
# mechanism for WIDENING lifetime-earnings inequality across the distribution.
#
# The `⊕`-over-types is the package's own `product` along a `:type` axis: each
# per-type block declares `:type` a size-1 singleton, `product` grows it to one
# slice per type, and the block's stages run each type's slice independently. The
# per-type ability profile rides `env.a`, a vector indexed by the type's position:
# each block's reward closure captures its own type index, so one shared `env`
# hands every type its own ability.
#
# Effort cost (same as `examples/human_capital`). New human capital `Q = a·(s·h)^γ`
# from time share `s` at ability `a` ⇒ to deliver gross investment
# `i = h' − (1−δ)h` the agent forgoes earnings on `s·h = (i/a)^{1/γ}`, i.e.
#   effort_cost(i; env) = env.R · (i / env.a[k])^{1/γ},  γ ∈ (0,1) ⇒ convex.
# The reward `R·h − effort_cost(h' − (1−δ)h)` is supermodular in `(h', h)`. Higher
# ability `a` lowers the cost — the engine of the cross-type investment gap.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct GKParams
    β       :: Float64 = 0.97                 # patience
    γ       :: Float64 = 0.7                  # Ben-Porath production curvature ∈ (0,1)
    δ       :: Float64 = 0.05                 # human-capital depreciation
    R       :: Float64 = 1.0                  # skill price (rental rate of human capital; earnings = R·h)
    N_age   :: Int     = 40                   # working-life length
    h0      :: Float64 = 2.0                  # human capital at labor-market entry
    N_h     :: Int     = 200                  # human-capital grid points
    h_min   :: Float64 = 1.0
    h_max   :: Float64 = 45.0
    # Permanent ability types. Each type has its own (a_young, a_old) ability profile
    # and a population share. Higher ability ⇒ cheaper human-capital production.
    type_names  :: NTuple{3, Symbol}  = (:low, :mid, :high)
    a_young     :: NTuple{3, Float64} = (0.22, 0.32, 0.46)   # ability to produce h, age 1, by type
    a_old       :: NTuple{3, Float64} = (0.03, 0.04, 0.06)   # ability at last working age, by type
    type_share  :: NTuple{3, Float64} = (0.30, 0.40, 0.30)   # population shares (sum to 1)
end

Base.Broadcast.broadcastable(p::GKParams) = Ref(p)

const gk_params = GKParams()

"Age-`t` ability for type `k` (`t = 1…N_age`, `k = 1…n_types`): a log-linear taper
from `a_young[k]` to `a_old[k]` — each ability type's declining ability-to-produce-
human-capital profile (Huggett–Ventura–Yaron form, indexed by Guvenen–Kuruşçu type)."
function ability_at_age(t::Integer, k::Integer, p = gk_params)
    s = (t - 1) / max(p.N_age - 1, 1)
    return exp((1 - s) * log(p.a_young[k]) + s * log(p.a_old[k]))
end


# Household chain assembly — ONE library block per type, `product` over types #
#----------------------------------------------------------------------------#

"""
Build one ability type's Ben-Porath block — an [`ArgmaxStage`](@ref) on the `:h`
axis over the pairwise investment reward, discounted by a
[`TimeDiscountingStage`](@ref) — against the shared layout whose `:type` axis is a
size-1 singleton that `product` grows to the type count. The reward closure
captures the type index `k` and reads that type's ability `env.a[k]`. No bespoke
household stage. Moments: the type's `mean_h` and `mean_earnings`, kept by
`:type`.
"""
function gk_block(k::Integer, p = gk_params)
    layout = GriddedLayout(
        :h    => GriddedContinuous(p.h_min, p.h_max, p.N_h),
        :type => Discrete([1]),                       # size-1 singleton; product grows it 1 → n
    )

    effort_cost(i; env) = i <= 0 ? 0.0 : env.R * (i / env.a[k])^(1 / p.γ)
    invest = ArgmaxStage(layout; axis = :h,
        reward = (; before, after, env) -> env.R * before -
            effort_cost(max(after - (1 - p.δ) * before, 0.0); env)) ∘
        TimeDiscountingStage(layout; β = p.β)

    return with_moments(invest;
        mean_h        = at_start(:h; by = :type),
        mean_earnings = at_start((; h, env) -> env.R * h; by = :type))
end

"""
The Guvenen–Kuruşçu household block: the direct sum over permanent ability types,
`product(gk_block(1), …, gk_block(n); axis = :type)`, of the Ben-Porath investment
block. The per-type ability path arrives through `env.a`, indexed by the type's
position; each block's closure captures its own type index. No bespoke household
stage; the block reports `mean_h` and `mean_earnings` by `:type`.
"""
function gk_household(p = gk_params)
    blocks = [gk_block(k, p) for k in 1:length(p.type_names)]
    return product(blocks...; axis = :type)
end

##############################################################################
# Klibanoff, Marinacci and Mukerji (2005), "A Smooth Model of Decision Making #
# under Ambiguity" — the portfolio choices of its Section 7                    #
##############################################################################

# The paper's examples split one dollar between two assets. The state ω is ω₁ or ω₂, and the
# investor is unsure of its law: it holds a second-order belief μ, probability ½ each on two models,
# π₀ with π₀(ω₁) = ¼ and π₁ with π₁(ω₁) = ¾. An allocation is ranked by the smooth model,
#
#     E_μ φ(E_π u(wealth)),     u(w) = −e^{−a·w},  φ(v) = −e^{−α·v},
#
# CARA risk aversion a within a model and constant ambiguity aversion α across models. The assets'
# gross payoffs per dollar are the paper's Table 1: f, the ambiguous asset, pays 2 in ω₁ and 1 in ω₂;
# l, risky but unambiguous, pays 3 or 1 on a fair coin independent of ω; δ, the safe asset, pays 1.15.
# Example 4 splits the dollar between δ and f, Example 5 between l and f.
#
# With φ exponential, φ⁻¹(E_μ φ(v)) = −(1/α)·log Σ_m μ_m·e^{−α·v_m}, which is the log-sum-exp of a
# logit at negative scale: `LogitChoiceStage` with ε = −1/α and cost C_m = −ε·log μ_m computes
# ε·log Σ_m e^{(v_m − C_m)/ε}, the same number. It ranks allocations as the smooth model does, being a
# monotone transform of it. At α = 0, φ is linear and the models are averaged by μ.
#
# One pass is the static problem, in time order:
#
#     Allocate ∘ Doubt ∘ Draw (∘ Toss)
#
#   Allocate — `ArgmaxStage` on `:x`: the amount put in the first asset (δ in Example 4, l in
#              Example 5), the rest in f.
#   Doubt    — the second-order belief over `:model`: `LogitChoiceStage` at ε = −1/α, or `MarkovStage`
#              with weights μ at α = 0.
#   Draw     — `MarkovStage` on `:omega`, its law the model's π.
#   Toss     — `MarkovStage` on `:coin`, ½ each, Example 5 only: the risky asset l's own draw.
#
# The block is solved by one `backward!` from the terminal utility u(wealth); there is no savings
# problem, so no steady state.

using HouseholdStages


# Parameters #
#------------#

# The paper's Section 7. The allocation grid runs past [0, 1]: the paper does not rule out a short
# position, and its Table 4 has one.
@kwdef struct KMMParams
    a      :: Float64 = 2.0             # absolute risk aversion of u
    α      :: Float64 = 2.0             # ambiguity aversion of φ; 0 is ambiguity neutral
    μ      :: Float64 = 0.5             # second-order weight on π₀; π₁ has the rest
    π0_ω1  :: Float64 = 0.25            # π₀(ω₁)
    π1_ω1  :: Float64 = 0.75            # π₁(ω₁)
    f      :: NTuple{2,Float64} = (2.0, 1.0)   # ambiguous asset's payoff in ω₁, ω₂
    l      :: NTuple{2,Float64} = (3.0, 1.0)   # risky asset's payoff on the coin's two halves
    δ      :: Float64 = 1.15            # safe asset's payoff
    assets :: Symbol  = :safe           # :safe, δ and f (Example 4); :risky, l and f (Example 5)
    x_lo   :: Float64 = -0.5            # amount in the first asset, the allocation grid
    x_hi   :: Float64 = 1.5
    N_x    :: Int     = 200_001         # a step of 1e-5
end

Base.Broadcast.broadcastable(p::KMMParams) = Ref(p)

const kmm_params = KMMParams()

"The amounts the investor may put in the first asset."
allocation_grid(p) = collect(range(p.x_lo, p.x_hi; length=p.N_x))

"The model's probability of ω₁, the model being 0 for π₀ and 1 for π₁."
prob_ω1(p, model) = model == 0 ? p.π0_ω1 : p.π1_ω1

"""
Terminal wealth from `x` in the first asset and the rest in f, in state `omega`, the coin's half
`coin` paying the risky asset in Example 5.
"""
wealth(p; x, omega, coin=1, _...) = x * (p.assets === :risky ? p.l[coin] : p.δ) + (1 - x) * p.f[omega]

"The utility u = −e^{−a·w} of each end cell's terminal wealth, the value `backward!` starts from."
terminal_utility(layout, p) = [-exp(-p.a * wealth(p; c...)) for c in cell_array(layout)]


# Investor block assembly #
#-------------------------#

"""
The layout with the given values on each axis, `:coin` only in Example 5. The axes the pass has yet
to reach hold one placeholder value.
"""
function kmm_layout(p; x=[0.0], model=[0], omega=[1], coin=[1])
    axes = (:x => Discrete(x), :model => Discrete(model), :omega => Discrete(omega))
    return GriddedLayout(axes..., (p.assets === :risky ? (:coin => Discrete(coin),) : ())...)
end

"""
The second-order belief over the two models, from `chosen` to `doubted`: the negative-ε logit at
ambiguity aversion α, or the plain average under μ at α = 0.
"""
function doubt_stage(chosen, doubted, p)
    weights = reshape([p.μ, 1 - p.μ], 2, 1)
    p.α == 0 && return MarkovStage(chosen, doubted; axis=:model, transition_matrix=weights)
    ε = -1 / p.α
    return LogitChoiceStage(chosen, doubted; axis=:model, cost_matrix=-ε .* log.(weights), ε)
end

"""
Build the Klibanoff–Marinacci–Mukerji investor block `Allocate ∘ Doubt ∘ Draw (∘ Toss)` for the
asset pair and ambiguity aversion in `p`, with the chosen amount in the first asset tabulated as
`allocation`.
"""
function kmm_household(p=kmm_params)
    grid = allocation_grid(p)
    start   = kmm_layout(p)
    chosen  = kmm_layout(p; x=grid)
    doubted = kmm_layout(p; x=grid, model=[0, 1])
    drawn   = kmm_layout(p; x=grid, model=[0, 1], omega=[1, 2])
    allocate = with_moments(ArgmaxStage(start, chosen; axis=:x, reward=zeros(p.N_x, 1));
                            allocation=policy((; cell) -> grid[cell.destinations]))
    draw = MarkovStage(doubted, drawn; axis=:omega,
                       transition_matrix=(; model) -> reshape([prob_ω1(p, model), 1 - prob_ω1(p, model)], 2, 1))
    hh = allocate ∘ doubt_stage(chosen, doubted, p) ∘ draw
    p.assets === :risky || return hh
    tossed = kmm_layout(p; x=grid, model=[0, 1], omega=[1, 2], coin=[1, 2])
    return hh ∘ MarkovStage(drawn, tossed; axis=:coin, transition_matrix=reshape([0.5, 0.5], 2, 1))
end

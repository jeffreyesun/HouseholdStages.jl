###########################################################################
# Mankiw and Reis (2002), "Sticky Information versus Sticky Prices"     #
###########################################################################

# Prices are flexible; information is not. A firm sets its price every period to the expectation of
# its desired price p* given what it knew at its last update. Each period, whatever has happened, a
# share λ of firms take in all current information, the paper's Calvo-like hazard. A firm last updated
# j periods ago prices at E_{t−j}[p*_t], minimising the expected squared gap between its price and p*,
# the paper's loss. The aggregate sticky-information Phillips curve, which sums these prices and
# feeds them back into p*, is the caller's.
#
# The block carries the truth and the firm's information on separate axes: `:target` is the desired
# price p* now, `:info` is p* as of the last update, and `:vintage` is the time since then. The price
# choice must read only `:info` and `:vintage`, so a `MarkovStage` on `:target` redraws p* from the
# firm's belief, p(p*_t ∣ p*_{t−j}), after the choice and before the loss reads it. Backward, that stage
# averages V under the belief, so the choice is the same in every cell that differs only in p*.
# Forward, at the steady state, it moves no mass: the firm's expectation is stale but rational, and
# since the update hazard ignores p*, the firms at each (info, vintage) already hold p* in the
# belief's proportions. The driver checks this to the solver's tolerance.
#
# One pass is one quarter, in time order:
#
#     Shock ∘ Age ∘ Learn ∘ Price ∘ Belief ∘ Loss ∘ Discount
#
#   Shock    — `MarkovStage` on `:target`: p* follows a Rouwenhorst AR(1).
#   Age      — `MarkovStage` on `:vintage`: with probability λ the firm updates and its vintage resets
#              to 0; otherwise it ages by one, the oldest level absorbing.
#   Learn    — `MarkovStage` on `:info`: a firm that has just updated records the current p*.
#   Price    — `ArgmaxStage` on `:price`: any price, at no cost; V reaching it is the expected loss.
#   Belief   — `MarkovStage` on `:target`: p* redrawn from the firm's belief given (info, vintage).
#   Loss     — `UtilityStage`: −(price − p*)².
#   Discount — `TimeDiscountingStage`.
#
# The oldest vintage, J, holds every firm last updated J or more quarters ago. Its belief is the exact
# posterior given that coarser knowledge, the mixture over vintages k ≥ J with weights λ(1 − λ)^{k−J}.

using HouseholdStages
using LinearAlgebra: I


# Parameters #
#------------#

# λ is the paper's quarterly baseline. The paper's p* is the nominal aggregate p + αy, driven by money
# growth; on a stationary grid p* is an AR(1) instead, and its scale is a normalisation.
@kwdef struct MankiwReisParams
    λ         :: Float64 = 0.25      # share of firms updating each quarter
    ρ         :: Float64 = 0.9       # persistence of the desired price
    σ         :: Float64 = 0.01      # its quarterly innovation
    β         :: Float64 = 0.99
    N_target  :: Int     = 7
    N_vintage :: Int     = 25        # vintages 0, …, J with J = N_vintage − 1
    N_price   :: Int     = 121       # 20(N_target − 1) + 1 puts every target on a price node
end

Base.Broadcast.broadcastable(p::MankiwReisParams) = Ref(p)

const mankiw_reis_params = MankiwReisParams()


# The desired price and the firm's belief #
#-----------------------------------------#

"""
Rouwenhorst discretisation of `x' = ρx + σε` into `n` states: `(grid, P)`, `P` row-stochastic. Its
conditional mean is exactly ρx and its stationary variance exactly σ²/(1 − ρ²).
"""
function rouwenhorst(ρ, σ, n)
    q = (1 + ρ) / 2
    P = [q 1-q; 1-q q]
    for m in 3:n
        Q = zeros(m, m)
        Q[1:m-1, 1:m-1] .+= q .* P
        Q[1:m-1, 2:m]   .+= (1 - q) .* P
        Q[2:m, 1:m-1]   .+= (1 - q) .* P
        Q[2:m, 2:m]     .+= q .* P
        Q[2:m-1, :]     ./= 2
        P = Q
    end
    ψ = σ * sqrt((n - 1) / (1 - ρ^2))
    return collect(range(-ψ, ψ; length=n)), P
end

"""
The firm's belief about p* now at each vintage, `B[j + 1][info, target]`: the j-step transition
`Pʲ` below the oldest vintage J, and at J the mixture λ Σₘ (1 − λ)ᵐ P^{J+m} = Pᴶ λ (I − (1 − λ)P)⁻¹.
"""
function beliefs(P, λ, N_vintage)
    J = N_vintage - 1
    B = [P^j for j in 0:J-1]
    return push!(B, P^J * λ * inv(I - (1 - λ) * P))
end

"The `[to, from]` matrix moving every level to the distribution `col`."
redraw(col) = repeat(col, 1, length(col))

"The `[to, from]` vintage transition: to 0 with probability λ, else one older, J absorbing."
function vintage_matrix(λ, N_vintage)
    K = zeros(N_vintage, N_vintage)
    K[1, :] .= λ
    for k in 1:N_vintage
        K[min(k + 1, N_vintage), k] += 1 - λ
    end
    return K
end

"The `[to, from]` matrix moving every level to level `i`."
record(i, n) = float.((1:n) .== i) * ones(1, n)


# Firm block assembly #
#---------------------#

"""
Build the Mankiw–Reis firm block over `(target, info, vintage, price)`, one pass a quarter. Attaches
the vintage shares, the squared price gap by vintage, the moments of the regressions of the price on
p* now and on p* at the last update, and the joint distribution entering and leaving the belief
redraw, `pre_belief` and `post_belief`, whose agreement is the check that it moves no mass.
"""
function mankiw_reis_firm(p=mankiw_reis_params)
    x, P = rouwenhorst(p.ρ, p.σ, p.N_target)
    B = beliefs(P, p.λ, p.N_vintage)
    layout = GriddedLayout(
        :target  => Discrete(x),
        :info    => Discrete(x),
        :vintage => Discrete(collect(0:p.N_vintage-1)),
        :price   => Discrete(collect(range(first(x), last(x); length=p.N_price))),
    )
    at(v) = findfirst(==(v), x)
    stay = Matrix(1.0I, p.N_target, p.N_target)

    shock = MarkovStage(layout; axis=:target, transition_matrix=permutedims(P))
    age   = MarkovStage(layout; axis=:vintage, transition_matrix=vintage_matrix(p.λ, p.N_vintage))
    learn = MarkovStage(layout; axis=:info,
        transition_matrix=(; target, vintage) -> vintage == 0 ? record(at(target), p.N_target) : stay)
    price = ArgmaxStage(layout; axis=:price, reward=zeros(p.N_price, p.N_price))
    believe = MarkovStage(layout; axis=:target,
        transition_matrix=(; info, vintage) -> redraw(B[vintage+1][at(info), :]))
    belief = with_moments(believe;
        pre_belief=at_start(1.0; by=axisnames(layout)), post_belief=at_end(1.0; by=axisnames(layout)))
    loss     = UtilityStage(layout; utility=(; target, price) -> -(price - target)^2)
    discount = TimeDiscountingStage(layout; β=p.β)

    return with_moments(shock ∘ age ∘ learn ∘ price ∘ belief ∘ loss ∘ discount;
        mass_by_vintage=at_end(1.0; by=:vintage),
        gap2_by_vintage=at_end((; target, price) -> (price - target)^2; by=:vintage),
        p_info_by_vintage=at_end((; price, info) -> price * info; by=:vintage),
        info2_by_vintage=at_end((; info) -> info^2; by=:vintage),
        p_target=at_end((; price, target) -> price * target),
        target2=at_end((; target) -> target^2),
        mean_price=at_end(:price))
end

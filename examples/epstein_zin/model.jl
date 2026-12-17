##############################################################################
# Epstein and Zin (1989) — the consumption and portfolio problem of Section 5 #
##############################################################################

# An agent with wealth x and no labor income consumes c and invests the rest in K assets at shares ω
# in the unit simplex, wealth evolving as x' = (x − c)·ω'r (5.1). Its utility is recursive (5.3),
#
#     J(x) = max_{c, ω} [c^ρ + β·μ(J(x'))^ρ]^{1/ρ},        μ(X) = (E X^α)^{1/α},
#
# so 1/(1 − ρ) is the elasticity of intertemporal substitution and 1 − α the relative risk aversion,
# μ the Kreps–Porteus certainty equivalent. Returns are i.i.d. here, the case the paper solves in
# closed form: J = A·x (5.4), the share maximises μ(ω'r) (5.6), and consumption is c = a·x with
# 1 − a = (β·μ*^ρ)^{1/(1−ρ)}, μ* the maximised certainty equivalent, and A = a^{(ρ−1)/ρ} (5.7–5.8).
# Two assets: a riskless one and a risky one with two equally likely returns, every return above
# one, as the bottom of the wealth grid requires.
#
# The block is two parts, in time order:
#
#   save   — `ConsumptionSavingsStage` from cash on hand x to savings s, utility c^ρ/ρ.
#   invest — `ArgmaxStage(:share) ∘ MarkovStage(:ret) ∘ PointwiseScaleStage ∘ WealthChangeStage ∘
#            ForgetfulSumStage(:share) ∘ ForgetfulSumStage(:ret)`: the share, the return's draw,
#            the wealth change x' = s·(R_f + ω·(r − R_f)), and the two axes summed out.
#
# The certainty equivalent's transforms are applied by hand between the parts. `invest` takes the
# expectation of (J/x)^α/α at x', which homogeneity makes nearly flat in x', and the scale stage
# multiplies it by x'^α, read at the start cell before the move, so the expectation is that of
# J(x')^α/α while the interpolation is of a nearly constant function. The savings grid is the cash
# grid divided by the returns, so that every landing x' stays on the cash grid.

using HouseholdStages


# Parameters #
#------------#

# Annual, chosen for illustration. ρ < 0 needs β·r̲^ρ < 1 (Theorem 5.1(b)), r̲ the lowest return:
# 0.95/1.005 here.
@kwdef struct EpsteinZinParams
    β       :: Float64 = 0.95
    ρ       :: Float64 = -1.0                     # EIS 1/(1 − ρ) = 0.5
    α       :: Float64 = -4.0                     # relative risk aversion 1 − α = 5
    R_f     :: Float64 = 1.10
    r       :: Vector{Float64} = [1.005, 1.245]   # the risky asset's returns
    p       :: Vector{Float64} = [0.5, 0.5]       # and their probabilities
    N_x     :: Int     = 800
    N_share :: Int     = 1001
    x_min   :: Float64 = 0.1
    x_max   :: Float64 = 1000.0
end

Base.Broadcast.broadcastable(p::EpsteinZinParams) = Ref(p)

const epstein_zin_params = EpsteinZinParams()

"The parameters `p` with risk aversion set by `α`."
with_alpha(p, α) = EpsteinZinParams(; (k => getfield(p, k) for k in fieldnames(EpsteinZinParams))..., α)

"The portfolio return ω'r of share `ω` in the risky asset when it returns `r`."
portfolio_return(p, ω, r) = p.R_f + ω * (r - p.R_f)


# The paper's closed form #
#-------------------------#

"The certainty equivalent μ(ω'r) of the portfolio return at share `ω`."
certainty_equivalent(p, ω) = sum(p.p .* portfolio_return.(p, ω, p.r) .^ p.α)^(1 / p.α)

"""
The i.i.d. solution of (5.4)–(5.8): the share ω* maximising μ(ω'r) on a fine grid of [0, 1], μ* at
it, the consumption rate a and the value's slope A in J = A·x.
"""
function closed_form(p)
    ωs    = range(0.0, 1.0; length = 1_000_001)
    share = ωs[argmax(certainty_equivalent.(p, ωs))]
    μstar = certainty_equivalent(p, share)
    a     = 1 - (p.β * μstar^p.ρ)^(1 / (1 - p.ρ))
    return (; share, μstar, a, A = a^((p.ρ - 1) / p.ρ))
end


# Household block assembly #
#--------------------------#

"""
The block's layouts. `cash` is the period's start, cash on hand x; `saved` savings s, on the cash
grid divided by the lowest and highest returns; `chosen` and `drawn` grow the share and the return,
and `landed` is the drawn state with wealth back on the cash grid.
"""
function ez_layouts(p = epstein_zin_params)
    R_lo, R_hi = min(p.R_f, minimum(p.r)), max(p.R_f, maximum(p.r))
    shares = collect(range(0.0, 1.0; length = p.N_share))
    landed = GriddedLayout(:wealth => GriddedContinuous(p.x_min, p.x_max, p.N_x; spacing = :log),
                           :share  => Discrete(shares), :ret => Discrete(p.r))
    drawn  = GriddedLayout(:wealth => GriddedContinuous(p.x_min / R_lo, p.x_max / R_hi, p.N_x; spacing = :log),
                           :share  => Discrete(shares), :ret => Discrete(p.r))
    chosen = resize_axis(drawn, :ret, 1)
    saved  = resize_axis(chosen, :share, 1)
    summed = resize_axis(landed, :share, 1)
    cash   = resize_axis(summed, :ret, 1)
    return (; cash, saved, chosen, drawn, landed, summed)
end

"""
Build the two parts of the Epstein–Zin block, `save` and `invest`, returned apart because the
certainty equivalent's transforms are applied between them by hand.
"""
function epstein_zin_household(p = epstein_zin_params)
    (; cash, saved, chosen, drawn, landed, summed) = ez_layouts(p)
    save   = ConsumptionSavingsStage(cash, saved; p.β, utility = CRRA(1 - p.ρ), method = :egm)
    pick   = ArgmaxStage(saved, chosen; axis = :share, reward = zeros(p.N_share, 1))
    draw   = MarkovStage(chosen, drawn; axis = :ret, transition_matrix = reshape(p.p, :, 1))
    scale  = PointwiseScaleStage(drawn; forward = 1.0,
                                 backward = (; wealth, share, ret) -> (wealth * portfolio_return(p, share, ret))^p.α)
    grow   = WealthChangeStage(drawn, landed; wealth_post = (; wealth, share, ret) -> wealth * portfolio_return(p, share, ret))
    invest = pick ∘ draw ∘ scale ∘ grow ∘ ForgetfulSumStage(landed; axis = :share) ∘ ForgetfulSumStage(summed; axis = :ret)
    return (; save, invest)
end


# The certainty equivalent's transforms #
#---------------------------------------#

"(J/x)^α/α on the cash grid `xs`, the value `invest` takes back; its scale stage restores x'^α."
certainty_argument(J, xs, p) = (J ./ xs) .^ p.α ./ p.α

"μ^ρ/ρ from M = E[J'^α]/α, the continuation `save` discounts."
continuation(M, p) = (p.α .* M) .^ (p.ρ / p.α) ./ p.ρ

"J from V = J^ρ/ρ, the value `save` returns."
recursive_value(V, p) = (p.ρ .* V) .^ (1 / p.ρ)

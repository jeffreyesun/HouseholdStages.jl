################################################################################
# Campbell and Viceira (1999; 2002, ch. 4) — predictable returns and hedging   #
################################################################################

# An infinitely lived investor with no labor income consumes out of wealth and splits its saving
# between a riskless asset at gross return R_f and stocks whose expected excess return x_t moves
# over time,
#
#     R_{t+1} − R_f = x_t + u_{t+1},        x_{t+1} = x̄ + φ·(x_t − x̄) + η_{t+1},
#
# with the return shock u and the predictor shock η jointly normal and negatively correlated
# (ρ < 0): a bad return today comes with better expected returns from tomorrow on. The investor's
# state is (wealth, x). The risky share θ(x) has a myopic part, which tracks x, and an
# intertemporal hedging part: stocks pay off when future opportunities worsen, so an investor more
# risk averse than log holds more of them than its one-period problem asks. With ρ = 0, or with
# log utility, the hedging part is zero.
#
# Each period, in time order:
#
#   savings      — `ConsumptionSavingsStage` on `:wealth`: consume, carry b' forward; CRRA γ.
#   share        — `ArgmaxStage` growing `:θ` from one level to the share grid: the risky share,
#                  chosen at (b', x) against next period's value.
#   draw         — `MarkovStage` growing `:s` to the nodes of the joint shock (u, η), a tensor
#                  Gauss–Hermite rule on the Cholesky factors.
#   returns      — `WealthChangeStage`: b' ↦ b'·(R_f + θ·(x + u_s))/(1 − δ).
#   forget_share — `ForgetfulSumStage` on `:θ`.
#   predictor    — `DeterministicContinuousStage` on `:x`: x ↦ x̄ + φ·(x − x̄) + η_s, mass split
#                  between the bracketing nodes.
#   forget_draw  — `ForgetfulSumStage` on `:s`.
#   exit, entry  — `ExogenousExit` at rate δ and `EntryStage` of newborns at wealth w₀, which give
#                  wealth a stationary cross-section (as in `merton`); survivors hold fair
#                  annuities, so returns are grossed up by 1/(1 − δ).
#
# The share is a level of the `:θ` axis, so it stays on the cell through the draw: one choice faces
# the return and the next predictor jointly, which is the correlation the hedging demand needs.
# The paper's Epstein–Zin utility is narrowed to its power-utility case ψ = 1/γ; in the paper's
# solution the share depends on ψ only through the mean consumption–wealth ratio.

using HouseholdStages
using LinearAlgebra


# Parameters #
#------------#

# Annual, chosen for illustration rather than taken from the paper's estimates. The wealth grid is
# fine because V ∝ w^(1−γ) is interpolated linearly between nodes, and the share's objective is flat
# enough near its optimum that a coarser grid's interpolation error moves it.
@kwdef struct CampbellViceiraParams
    β     :: Float64 = 0.97
    γ     :: Float64 = 4.0                       # relative risk aversion
    R_f   :: Float64 = 1.02                      # gross riskless return
    x̄     :: Float64 = 0.06                      # mean expected excess return
    σ_u   :: Float64 = 0.16                      # sd of the unexpected excess return
    σ_x   :: Float64 = 0.03                      # unconditional sd of the expected excess return
    φ     :: Float64 = 0.90                      # persistence of x
    ρ     :: Float64 = -0.90                     # corr(u, η)
    δ     :: Float64 = 0.05                      # death hazard
    w0    :: Float64 = 1.0                       # newborn wealth
    N_w   :: Int     = 300
    w_min :: Float64 = 0.03
    w_max :: Float64 = 30.0
    N_x   :: Int     = 15                        # predictor nodes on x̄ ± 3σ_x
    θ_max :: Float64 = 2.0
    N_θ   :: Int     = 81                        # share grid on [0, θ_max]
    n_u   :: Int     = 5                         # Gauss–Hermite nodes on the return factor
    n_e   :: Int     = 3                         # … and on the predictor's own factor
end

Base.Broadcast.broadcastable(p::CampbellViceiraParams) = Ref(p)

const campbell_viceira_params = CampbellViceiraParams()

"The sd `σ_x·√(1 − φ²)` of the predictor shock η."
σ_η(p) = p.σ_x * sqrt(1 - p.φ^2)


# The joint shock #
#-----------------#

"Gauss–Hermite nodes and weights for a standard normal, by the Golub–Welsch eigenproblem."
function gauss_hermite(n)
    F = eigen(SymTridiagonal(zeros(n), sqrt.(1.0:n-1)))
    return F.values, F.vectors[1, :] .^ 2
end

"""
The nodes `(u, η, weight)` of the joint shock: `u = σ_u·ε₁` and `η = σ_η·(ρ·ε₁ + √(1 − ρ²)·ε₂)` on
the tensor Gauss–Hermite rule over independent standard normals `(ε₁, ε₂)`.
"""
function shock_nodes(p = campbell_viceira_params)
    ε₁, w₁ = gauss_hermite(p.n_u)
    ε₂, w₂ = gauss_hermite(p.n_e)
    u = vec(p.σ_u .* ε₁ .* ones(p.n_e)')
    η = vec(σ_η(p) .* (p.ρ .* ε₁ .+ sqrt(1 - p.ρ^2) .* ε₂'))
    return (; u, η, weight = vec(w₁ .* w₂'))
end


# Household chain assembly #
#--------------------------#

"The layout with the share grid and the shock nodes at full size; the chain's other layouts resize them to one level."
function cv_full_layout(p = campbell_viceira_params)
    return GriddedLayout(
        :wealth  => GriddedContinuous(p.w_min, p.w_max, p.N_w; spacing = :log, shift = p.w_min),
        :x       => GriddedContinuous(p.x̄ - 3p.σ_x, p.x̄ + 3p.σ_x, p.N_x),
        :θ       => Discrete(collect(range(0.0, p.θ_max; length = p.N_θ))),
        :s       => Discrete(collect(1:p.n_u * p.n_e)),
        :exiting => Discrete([0]))
end

"""
Newborns: mass δ at the wealth node nearest `w₀`, spread over the predictor grid by the
normal density of its unconditional distribution.
"""
function cv_newborns(layout, p = campbell_viceira_params)
    w_grid, x_grid = axis_grid(layout, :wealth), axis_grid(layout, :x)
    π_x = exp.(-((x_grid .- p.x̄) ./ p.σ_x) .^ 2 ./ 2)
    newborns = zeros(layout_size(layout))
    newborns[argmin(abs.(w_grid .- p.w0)), :, 1, 1, 1] .= p.δ .* π_x ./ sum(π_x)
    return newborns
end

"""
Build the Campbell–Viceira block `savings ∘ share ∘ draw ∘ returns ∘ forget_share ∘ predictor ∘
forget_draw ∘ exit ∘ entry` over `(wealth, x)`. The savings stage carries mass and consumption by
`(wealth, x)`; the draw, the first stage to see the chosen share on the cell, carries mass and
the mass-weighted share by `(wealth, x)`.
"""
function campbell_viceira_household(p = campbell_viceira_params)
    full    = cv_full_layout(p)
    shocked = resize_axis(full, :θ, 1)
    chosen  = resize_axis(full, :s, 1)
    layout  = resize_axis(shocked, :s, 1)
    (; u, η, weight) = shock_nodes(p)
    annuity = 1 / (1 - p.δ)

    savings = with_moments(ConsumptionSavingsStage(layout; β = p.β, utility = CRRA(p.γ), method = :egm);
        mass        = at_start(1.0;           by = (:wealth, :x)),
        consumption = at_start(consumption(); by = (:wealth, :x)))
    share = ArgmaxStage(layout, chosen; axis = :θ, reward = zeros(p.N_θ, 1))
    draw  = with_moments(MarkovStage(chosen, full; axis = :s, transition_matrix = reshape(weight, :, 1));
        held       = at_start(1.0; by = (:wealth, :x)),
        share_held = at_start(:θ;  by = (:wealth, :x)))
    returns      = WealthChangeStage(full;
        wealth_post = (; wealth, x, θ, s) -> annuity * wealth * (p.R_f + θ * (x + u[s])))
    forget_share = ForgetfulSumStage(full; axis = :θ)
    predictor    = DeterministicContinuousStage(shocked; axis = :x,
        destination = (; x, s) -> p.x̄ + p.φ * (x - p.x̄) + η[s])
    forget_draw  = ForgetfulSumStage(shocked; axis = :s)
    exit         = ExogenousExit(layout; survival = 1 - p.δ, bequest = 0.0)
    entry        = EntryStage(layout; entry = cv_newborns(layout, p))

    hh = savings ∘ share ∘ draw ∘ returns ∘ forget_share ∘ predictor ∘ forget_draw ∘ exit ∘ entry
    return moments_at_end(hh; mean_wealth = :wealth)
end

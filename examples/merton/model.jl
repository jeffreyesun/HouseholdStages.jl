#############################################################
# Merton (1969) — consumption and a risky share, no labor income #
#############################################################

# An investor with no labor income splits wealth between consumption and saving, and saving between
# a riskless asset and a risky one with a Gaussian excess return. Under constant relative risk
# aversion the problem is homothetic: the risky share is the same at every level of wealth, close to
# the Merton share `μ/(σ_rra·σ_x²)`, and consumption is a constant fraction of wealth. Investors die
# at rate `δ` and are replaced by newborns holding `w₀`, which gives wealth a stationary
# cross-section. Survivors hold actuarially fair annuities, so every return is grossed up by
# `1/(1 − δ)`; the investor's problem is Merton's in discrete time, with the survival-adjusted
# discount factor `β·(1 − δ)^σ`. The geometric wealth grid keeps the discretised problem homothetic.
#
# Household block, in time order:
#
#   ConsumptionSavings ∘ Portfolio ∘ Exit ∘ Entry

using HouseholdStages


# Parameters #
#------------#

@kwdef struct MertonParams
    β     :: Float64 = 0.97
    σ     :: Float64 = 3.0                       # relative risk aversion
    R_f   :: Float64 = 1.02
    μ_x   :: Float64 = 0.04                      # mean excess return
    σ_x   :: Float64 = 0.20                      # sd of the excess return
    δ     :: Float64 = 0.05                      # death hazard
    w0    :: Float64 = 1.0                       # newborn wealth
    N_w   :: Int     = 150
    w_min :: Float64 = 0.02
    w_max :: Float64 = 50.0
end

Base.Broadcast.broadcastable(p::MertonParams) = Ref(p)

const merton_params = MertonParams()

"The continuous-time Merton share `μ/(σ_rra·σ_x²)`."
merton_share(p) = p.μ_x / (p.σ * p.σ_x^2)


# Household chain assembly #
#--------------------------#

"""
Build the Merton block `ConsumptionSavings ∘ Portfolio ∘ Exit ∘ Entry`. The savings stage carries
mass, wealth and consumption by wealth node; the portfolio stage carries mass and the chosen share
by wealth node.
"""
function merton_household(p = merton_params)
    layout = GriddedLayout(
        :wealth  => GriddedContinuous(p.w_min, p.w_max, p.N_w; spacing = :log, shift = p.w_min),
        :exiting => Discrete([0]))
    w_grid = axis_grid(layout, :wealth)

    newborns = zeros(layout_size(layout))
    newborns[argmin(abs.(w_grid .- p.w0)), 1] = p.δ

    savings   = with_moments(ConsumptionSavingsStage(layout; β = p.β, utility = CRRA(p.σ), method = :egm);
        mass        = at_start(1.0;           by = :wealth),
        cash        = at_start(:wealth;       by = :wealth),
        consumption = at_start(consumption(); by = :wealth))
    annuity   = 1 / (1 - p.δ)
    portfolio = with_moments(GaussianLoadingStage(layout;
            anchor = annuity * p.R_f, increment_mean = annuity * p.μ_x, increment_sd = annuity * p.σ_x);
        held  = at_start(1.0;                  by = :wealth),
        share = at_start((; cell) -> cell.θstar; by = :wealth))
    exit      = ExogenousExit(layout; survival = 1 - p.δ, bequest = 0.0)
    entry     = EntryStage(layout; entry = newborns)

    hh = savings ∘ portfolio ∘ exit ∘ entry
    return moments_at_end(hh; mean_wealth = :wealth)
end

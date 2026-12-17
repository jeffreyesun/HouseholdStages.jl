#############################################################
# Samuelson (1969) — a risky share over a finite life        #
#############################################################

# An investor with no labor income lives `N` periods. Each period it consumes part of its wealth
# and splits the rest between a riskless asset and a risky one with a Gaussian excess return; at
# the last age it consumes everything. Under constant relative risk aversion the risky share is the
# same at every age and every wealth level, while the share of wealth consumed rises with age to
# one. A cohort of newborns holding `w₀` enters each period and the oldest leave, so the
# cross-section of ages is stationary with mass `1/N` at each.
#
# Household block, in time order:
#
#   ConsumptionSavings ∘ Portfolio ∘ Settle ∘ AdvanceAge ∘ Entry

using HouseholdStages


# Parameters #
#------------#

@kwdef struct SamuelsonParams
    β     :: Float64 = 0.96
    σ     :: Float64 = 3.0                       # relative risk aversion
    R_f   :: Float64 = 1.02
    μ_x   :: Float64 = 0.04                      # mean excess return
    σ_x   :: Float64 = 0.20                      # sd of the excess return
    N     :: Int     = 20                        # ages
    w0    :: Float64 = 1.0                       # wealth at the first age
    N_w   :: Int     = 250
    w_min :: Float64 = 1e-5
    w_max :: Float64 = 20.0
end

Base.Broadcast.broadcastable(p::SamuelsonParams) = Ref(p)

const samuelson_params = SamuelsonParams()


# Household chain assembly #
#--------------------------#

"""
Build the finite-life block `ConsumptionSavings ∘ Portfolio ∘ Settle ∘ AdvanceAge ∘ Entry`.

Wealth lives on a geometric grid, which keeps the discretised problem homothetic. Saving lands on the
same grid moved down one node, so even the poorest cell keeps positive consumption, and `Settle` puts
next period's wealth back on the state grid; with every value finite, the age shift never meets an
infinite one. The savings stage solves by the endogenous-grid method, its concavity guard skipped
because the last age's continuation is flat. The savings stage carries cash on hand by age; the
portfolio stage carries mass, saving and the chosen share by saving node and age.
"""
function samuelson_household(p = samuelson_params)
    w_grid = axisvalues(GriddedContinuous(p.w_min, p.w_max, p.N_w; spacing = :log, shift = p.w_min))
    ages   = :age => Discrete(collect(1:p.N))
    layout = GriddedLayout(:wealth => GriddedContinuous(w_grid), ages)
    saved  = GriddedLayout(:wealth => GriddedContinuous(w_grid .* (w_grid[1] / w_grid[2])), ages)
    by     = (:wealth, :age)

    newborns = zeros(layout_size(layout))
    newborns[argmin(abs.(w_grid .- p.w0)), 1] = 1 / p.N

    savings   = with_moments(ConsumptionSavingsStage(layout, saved; β = p.β, utility = CRRA(p.σ),
                                                     method = :egm, skip_concavity_check = true);
        cash  = at_start(:wealth; by = :age))
    portfolio = with_moments(GaussianLoadingStage(saved;
            anchor = p.R_f, increment_mean = p.μ_x, increment_sd = p.σ_x);
        held  = at_start(1.0;                    by),
        saved = at_start(:wealth;                by = :age),
        share = at_start((; cell) -> cell.θstar; by))
    settle    = WealthChangeStage(saved, layout; wealth_post = (; wealth) -> wealth)
    age       = AdvanceAgeStage(layout; absorb_top = false)        # the oldest leave
    entry     = EntryStage(layout; entry = newborns)

    hh = savings ∘ portfolio ∘ settle ∘ age ∘ entry
    return with_moments(hh; mean_wealth = at_end(:wealth; by = :age))
end

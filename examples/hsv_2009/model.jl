#########################################################################
# Partial insurance with a progressive tax — Heathcote, Storesletten    #
# and Violante (2014, 2017)                                             #
#########################################################################

# The random-walk permanent wage and perpetual-youth demographics follow Heathcote, Storesletten and
# Violante (2014, AER), the tax function `λ·y^(1−τ)` their 2017 QJE paper. Log wages are the sum of
# a permanent component, a random walk, and an iid transitory component.
# Households insure the two shocks partly: by saving, which smooths transitory shocks well and
# permanent ones hardly at all, and through a progressive tax, which passes only a share `1 − τ` of
# any log wage change into log disposable income. Lives end at rate `δ` and newborns start at the
# middle of the permanent grid with no wealth, so the random walk has a stationary cross-section
# across cohorts; survivors hold actuarially fair annuities.
#
# Household block, in time order:
#
#   PermanentShock ∘ TransitoryShock ∘ Receipt ∘ ConsumptionSavings ∘ Exit ∘ Entry

using HouseholdStages


# Parameters #
#------------#

@kwdef struct HSVParams
    β   :: Float64 = 0.97
    σ   :: Float64 = 2.0
    δ   :: Float64 = 0.025                     # death hazard (expected working life 40 years)
    τ   :: Float64 = 0.15                      # progressivity: disposable income λ·y^(1−τ)
    λ   :: Float64 = 1.0
    # Permanent component: a random walk on a log grid, steps of ±Δ, reflected at the ends; ±3.0
    # wide, so each end holds under 0.05% of the mass.
    N_z :: Int     = 31
    Δ   :: Float64 = 0.20
    p_step :: Float64 = 0.125                  # each of up and down; innovation variance 2·p_step·Δ² = 0.01
    # Transitory component: iid on three log levels.
    ν_log  :: Vector{Float64} = [-0.25, 0.0, 0.25]
    p_ν    :: Vector{Float64} = [0.25, 0.50, 0.25]
    N_w   :: Int     = 200
    w_max :: Float64 = 300.0
end

Base.Broadcast.broadcastable(p::HSVParams) = Ref(p)

const hsv_params = HSVParams()


# Income process #
#----------------#

"Row-stochastic random walk on `n` levels: up and down `q` each, the excess at an end kept in place."
function random_walk_matrix(n, q)
    P = zeros(n, n)
    for i in 1:n
        P[i, max(i - 1, 1)] += q
        P[i, min(i + 1, n)] += q
        P[i, i]             += 1 - 2q
    end
    return P
end

"Disposable income from the two log wage components."
disposable(permanent, transitory, p) = p.λ * exp((1 - p.τ) * (permanent + transitory))


# Household chain assembly #
#--------------------------#

"""
Build the partial-insurance block. The savings stage carries, by permanent and transitory state, the
mass, mean log consumption and mean log disposable income entering it, and the moments of their
squares.
"""
function hsv_household(p = hsv_params)
    half   = (p.N_z - 1) ÷ 2
    z_log  = p.Δ .* collect(-half:half)
    P_ν    = repeat(p.p_ν', length(p.ν_log))                  # iid: identical rows

    layout = GriddedLayout(
        :wealth     => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :permanent  => Discrete(z_log),
        :transitory => Discrete(p.ν_log),
        :exiting    => Discrete([0]))

    newborns = zeros(layout_size(layout))
    newborns[1, half + 1, :, 1] .= p.δ .* p.p_ν                # no wealth, median permanent wage

    logc(; wealth, cell) = (c = wealth - cell.destinations; c > 0 ? log(c) : 0.0)   # c ≤ 0 only on cells no mass reaches
    logy(; permanent, transitory) = log(disposable(permanent, transitory, p))
    by = (:permanent, :transitory)

    shock_z = MarkovStage(layout; axis = :permanent,  transition_matrix = random_walk_matrix(p.N_z, p.p_step)')
    shock_ν = MarkovStage(layout; axis = :transitory, transition_matrix = P_ν')
    receipt = IncomeStage(layout;
        wealth_post = (; wealth, permanent, transitory, env) ->
            (1 + env.r) / (1 - p.δ) * wealth + disposable(permanent, transitory, p))
    savings = with_moments(ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)));
        mass  = at_start(1.0; by),
        logc  = at_start(logc; by),
        logc² = at_start((; wealth, cell) -> logc(; wealth, cell)^2),
        logy² = at_start((; permanent, transitory) -> logy(; permanent, transitory)^2),
        logy  = at_start(logy; by))
    exit    = ExogenousExit(layout; survival = 1 - p.δ, bequest = 0.0)
    entry   = EntryStage(layout; entry = newborns)

    hh = shock_z ∘ shock_ν ∘ receipt ∘ savings ∘ exit ∘ entry
    return moments_at_end(hh; mean_wealth = :wealth,
        top_wealth = (; wealth) -> wealth > p.w_max / 3 ? 1.0 : 0.0)
end

"Exogenous interest rate."
hsv_env(; r = 0.02) = (; r)

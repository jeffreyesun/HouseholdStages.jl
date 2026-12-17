#########################################################################################
# Heathcote, Storesletten and Violante (2014) — hours under insurable and uninsurable wage risk #
#########################################################################################

# A household's log wage is α + ε. The permanent component α follows a random walk and cannot be
# insured; the component ε is drawn afresh each period and is fully insured. Following the family
# reading of full insurance, the household chooses an hours schedule across the ε states it might
# draw and pools the earnings: with utility log c − ψ·h^{1+1/φ}/(1+1/φ), the schedule's shape is
# fixed by the first-order conditions, h(ε) = H·e^{φε}, so the choice is the one level H. Pooled
# earnings are w·e^α·H·E[e^{(1+φ)ε}], and the expected disutility ψ·H^{1+1/φ}·E[e^{(1+φ)ε}]/(1+1/φ).
# Households die at a constant rate and are replaced by newborns at α = 0 with no wealth, which
# gives the random walk a stationary cross-section; annuities pay survivors the wealth of the dead.
#
#   Permanent ∘ ChooseHours ∘ Receipt ∘ ConsumptionSavings ∘ ExogenousExit ∘ Entry
#
# Prices are exogenous (partial equilibrium).

using HouseholdStages


# Parameters #
#------------#

@kwdef struct HSVParams
    β     :: Float64 = 0.96
    r     :: Float64 = 0.02
    w     :: Float64 = 1.0
    δ     :: Float64 = 0.03                        # death rate
    φ     :: Float64 = 0.5                         # Frisch elasticity
    ψ     :: Float64 = 18.0                        # disutility scale
    σ²_α  :: Float64 = 0.0065                      # variance of the yearly innovation to α
    Δα    :: Float64 = 0.12                        # step of the α random walk
    N_α   :: Int     = 33
    ε_grid :: Vector{Float64} = [-0.71, 0.0, 0.71] # insurable component, variance 0.17
    π_ε    :: Vector{Float64} = [1/6, 2/3, 1/6]
    H_grid :: Vector{Float64} = collect(range(0.20, 0.50; length = 16))
    N_w   :: Int     = 50
    w_max :: Float64 = 30.0
end

Base.Broadcast.broadcastable(p::HSVParams) = Ref(p)

const hsv_params = HSVParams()


# Wage process and the insured schedule #
#---------------------------------------#

"The α grid, centred on zero."
α_grid(p) = p.Δα .* collect(-(p.N_α ÷ 2):(p.N_α ÷ 2))

"""
The α random walk as a row-stochastic matrix: a step of ±Δα each with probability σ²_α/(2Δα²),
reflected at the edges of the grid.
"""
function random_walk_matrix(p)
    q = p.σ²_α / (2 * p.Δα^2)
    P = zeros(p.N_α, p.N_α)
    for i in 1:p.N_α
        P[i, max(i - 1, 1)]   += q
        P[i, min(i + 1, p.N_α)] += q
        P[i, i]               += 1 - 2q
    end
    return P
end

"`E[e^{(1+φ)ε}]`, the weight of the insured schedule in both pooled earnings and expected disutility."
schedule_weight(p) = sum(p.π_ε .* exp.((1 + p.φ) .* p.ε_grid))

"Expected disutility of the schedule at level `H`."
schedule_disutility(H, p) = p.ψ * H^(1 + 1 / p.φ) / (1 + 1 / p.φ) * schedule_weight(p)

"Pooled earnings of the schedule at level `H` and permanent component `α`."
pooled_earnings(H, α, p) = p.w * exp(α) * H * schedule_weight(p)


# Household block #
#-----------------#

"""
The HSV household block. `ChooseHours` carries hours and mass by α; `ConsumptionSavings` carries
consumption by α.
"""
function hsv_household(p = hsv_params)
    n_H    = length(p.H_grid)
    layout = GriddedLayout(
        :wealth  => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :α       => Discrete(α_grid(p)),
        :hours   => Discrete(p.H_grid),
        :exiting => Discrete([0]),
    )
    newborns = zeros(p.N_w, p.N_α, n_H, 1)
    newborns[1, p.N_α ÷ 2 + 1, 1, 1] = p.δ                             # no wealth, α = 0

    permanent = MarkovStage(layout; axis = :α, transition_matrix = random_walk_matrix(p)')
    choose    = with_moments(
        ArgmaxStage(layout; axis = :hours,
            reward = repeat([-schedule_disutility(H, p) for H in p.H_grid], 1, n_H));
        H_by_α    = at_end(:hours; by = :α),
        mass_by_α = at_end(1.0; by = :α))
    receipt   = WealthChangeStage(layout; axis = :wealth,                  # annuity return on wealth
        wealth_post = (; wealth, α, hours, env) ->
            (1 + env.r) / (1 - p.δ) * wealth + pooled_earnings(hours, α, p))
    savings   = with_moments(
        ConsumptionSavingsStage(layout; β = p.β, axis = :wealth, utility = (; c) -> log(c));
        C_by_α = at_start(consumption(); by = :α))
    exit      = ExogenousExit(layout; survival = 1 - p.δ, bequest = 0.0)
    entry     = EntryStage(layout; entry = newborns)

    hh = permanent ∘ choose ∘ receipt ∘ savings ∘ exit ∘ entry
    return moments_at_end(hh; mean_wealth = :wealth, var_α = (; α) -> α^2, pop = 1.0)
end

"Exogenous env: the return on wealth."
hsv_env(p = hsv_params) = (; p.r)

###########################################################################
# Kaplan, Mitman and Violante (2020) — owners, renters, mortgages and default #
###########################################################################

# A household holds total wealth (its house at price q plus its net bond position), rents or owns
# a house of one of two sizes, and is either in good credit standing or excluded after a default.
# An owner lives in its house; a renter rents as many housing services as it likes at rent ρ.
# Net bonds below zero are a mortgage, charged the mortgage rate, and at the end of each period an
# owner's mortgage may not exceed a share λ of its house value. A house-price fall can push an
# owner's total wealth below zero; it may then default, losing its house and its mortgage,
# paying a utility penalty and losing access to mortgages until it is readmitted.
#
#   Price ∘ Default ∘ Foreclose ∘ Repossess ∘ Sell ∘ Buy ∘ Income ∘ ConsumptionSavings ∘ Collateral
#     ∘ Readmit ∘ Shock
#
# House prices and the beliefs behind them are the caller's: the env carries this period's price
# q and last period's q_last, and the path the caller hands the transition solver is the path the
# household expects.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct KMVParams
    β    :: Float64 = 0.95
    γ    :: Float64 = 0.20                      # CES weight on housing services
    σ    :: Float64 = 1.50                      # CES elasticity between goods and housing
    r    :: Float64 = 0.02                      # bond return
    r_m  :: Float64 = 0.04                      # mortgage rate
    δ    :: Float64 = 0.02                      # housing depreciation
    χ    :: Float64 = 0.10                      # maintenance, a share of rent
    ρ    :: Float64 = 0.11                      # rent per unit of size
    q    :: Float64 = 2.0                       # steady-state house price per unit of size
    λ    :: Float64 = 0.95                      # maximum loan-to-value at the end of a period
    default_penalty :: Float64 = 0.2            # utility cost of default
    ψ    :: Float64 = 0.20                      # yearly probability an excluded household is readmitted
    z_grid :: Vector{Float64} = [0.6, 1.0, 1.4]
    P_z    :: Matrix{Float64} = [0.7 0.2 0.1;
                                 0.2 0.6 0.2;
                                 0.1 0.2 0.7]
    h_sizes :: Vector{Float64} = [0.0, 1.0, 2.0]   # renter, small house, large house
    N_neg :: Int     = 9                         # wealth nodes below zero, for owners under water
    w_min :: Float64 = -2.0
    N_pos :: Int     = 36
    w_max :: Float64 = 20.0
end

Base.Broadcast.broadcastable(p::KMVParams) = Ref(p)

const kmv_params = KMVParams()


# Grid, preferences and budget #
#------------------------------#

"Total-wealth grid: evenly spaced below zero, log-spaced above."
wealth_grid(p) = vcat(collect(range(p.w_min, 0.0; length = p.N_neg + 1))[1:end-1],
                      axis_grid(GriddedLayout(:w => GriddedContinuous(0.0, p.w_max, p.N_pos; spacing = :log)), :w))

"CES price index of the goods-housing bundle, goods the numéraire."
price_index(p) = ((1 - p.γ)^p.σ + p.γ^p.σ * p.ρ^(1 - p.σ))^(1 / (1 - p.σ))

"Log of the CES bundle of goods `c` and housing services `s`."
bundle_utility(c, s, p) = log((1 - p.γ) * c^((p.σ - 1) / p.σ) + p.γ * s^((p.σ - 1) / p.σ)) * p.σ / (p.σ - 1)

"""
Flow utility of spending `c`: a renter splits it between goods and services rented at ρ (log
indirect utility); an owner spends it all on goods and lives in its own house, `h` units of services.
"""
flow_utility(c, h, p) = h > 0 ? bundle_utility(c, h, p) : log(c / price_index(p))

"Cash on hand: interest on net bonds `wealth − q·h` (the mortgage rate when negative) and labour income, less the owner's maintenance and depreciation."
function cash_on_hand(wealth, h, income, env, p)
    net_bond = wealth - env.q * h
    return wealth + net_bond * (net_bond >= 0 ? p.r : p.r_m) + income - (p.ρ * p.χ + p.δ) * h
end

"""
The buying gate as a reward over the housing axis, `M[after, before]`: a renter in good standing
may buy a house whose down payment (1 − λ)·q·h′ its wealth covers, or keep renting; an owner keeps
its house. `-Inf` marks a move that is not allowed.
"""
function buy_reward(wealth, status, q, p)
    allowed(before, after) = before == 0 ? (after == 0 || (status == 1 && wealth >= (1 - p.λ) * q * after)) :
                                           after == before
    return [allowed(before, after) ? 0.0 : -Inf for after in p.h_sizes, before in p.h_sizes]
end

"Whether an end-of-period position violates the collateral limit: a renter may not borrow, an owner may borrow up to λ·q·h."
violates_collateral(wealth, h, q, p) = wealth < (h > 0 ? (1 - p.λ) * q * h : 0.0)


# Household block #
#-----------------#

"""
The KMV household block. `Default` carries the excluded mass entering and leaving it, whose
difference is this period's defaults; `ConsumptionSavings` carries aggregate consumption.
"""
function kmv_household(p = kmv_params)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(wealth_grid(p)),
        :income => Discrete(p.z_grid),
        :h      => GriddedContinuous(p.h_sizes),
        :status => Discrete([1, 2]),                                    # 1 good standing, 2 excluded
    )
    excluded = (; status) -> Float64(status == 2)

    price      = AssetPriceChangeStage(layout; holdings_axis = :h)
    default    = with_moments(
        DefaultStage(layout; axis = :status, default_penalty = p.default_penalty,
                     avail = (; before, after) -> before == 1 || after == 2);
        excluded_before = at_start(excluded), excluded_after = at_end(excluded))
    foreclose  = WealthChangeStage(layout; axis = :wealth,             # house and mortgage both go
        wealth_post = (; wealth, h, status, env) -> status == 2 ? max(wealth - env.q * h, 0.0) : wealth)
    repossess  = WealthChangeStage(layout; axis = :h, wealth_post = (; h, status) -> status == 2 ? 0.0 : h)
    sell       = SellHomeStage(layout; axis = :h)
    buy        = ArgmaxStage(layout; axis = :h,
        reward = (; wealth, status, env) -> buy_reward(wealth, status, env.q, p))
    income     = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, h, income, env) -> cash_on_hand(wealth, h, income, env, p))
    savings    = with_moments(
        ConsumptionSavingsStage(layout; β = p.β, axis = :wealth, utility = (; c, h) -> flow_utility(c, h, p));
        C = at_start(consumption()))
    collateral = BorrowingConstraintStage(layout;
        infeasible = (; wealth, h, env) -> violates_collateral(wealth, h, env.q, p))
    readmit    = MarkovStage(layout; axis = :status, transition_matrix = [1.0 0.0; p.ψ 1-p.ψ]')
    shock      = MarkovStage(layout; axis = :income, transition_matrix = p.P_z')

    hh = price ∘ default ∘ foreclose ∘ repossess ∘ sell ∘ buy ∘ income ∘ savings ∘ collateral ∘
         readmit ∘ shock
    return moments_at_end(hh;
        own_rate      = (; h) -> Float64(h > 0),
        mean_wealth   = :wealth,
        mortgage_debt = (; wealth, h, env) -> max(env.q * h - wealth, 0.0),
        housing_value = (; h, env) -> env.q * h)
end

"The env at house price `q` after `q_last`."
kmv_env(q = kmv_params.q; q_last = q) = (; q, q_last)

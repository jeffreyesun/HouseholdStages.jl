###########################################################################
# Berger, Guerrieri, Lorenzoni and Vavra (2018) — house prices and consumption #
###########################################################################

# A household holds total wealth (its house at price q plus its net bond position) and either
# rents or owns a house of one of two sizes. Each period its house is revalued at the new price,
# an owner may sell and a renter may buy, it receives labour income, interest on net bonds (the
# mortgage rate when they are negative) and the net rental value of the house it owns, and it
# consumes and saves. A change Δq in the house price moves an owner's wealth by Δq·h; the BGLV
# formula approximates the consumption response as that change times the owner's marginal
# propensity to consume, and steady_state.jl compares the two.
#
#   Price ∘ Sell ∘ Buy ∘ Income ∘ ConsumptionSavings ∘ Shock
#
# The house price path is the caller's: the env carries this period's price q, last period's
# q_last, and the rent, which moves with the price.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct BGLVParams
    β   :: Float64 = 0.95
    γ   :: Float64 = 0.20                       # CES weight on housing services
    σ   :: Float64 = 1.50                       # CES elasticity between goods and housing
    r   :: Float64 = 0.03                       # bond return
    r_m :: Float64 = 0.06                       # mortgage rate on negative net bonds
    δ   :: Float64 = 0.02                       # housing depreciation
    χ   :: Float64 = 0.10                       # maintenance, a share of rent
    q   :: Float64 = 2.0                        # house price per unit of size
    rent_price :: Float64 = 0.07                # rent per unit of size, as a share of the price
    z_grid :: Vector{Float64} = [0.6, 1.0, 1.4]
    P_z    :: Matrix{Float64} = [0.7 0.2 0.1;
                                 0.2 0.6 0.2;
                                 0.1 0.2 0.7]
    h_sizes :: Vector{Float64} = [0.0, 1.0, 2.0]   # renter, small house, large house
    N_w   :: Int     = 40
    w_max :: Float64 = 20.0
end

Base.Broadcast.broadcastable(p::BGLVParams) = Ref(p)

const bglv_params = BGLVParams()


# Preferences and budget #
#------------------------#

"CES price index of the goods-housing bundle at rent `ρ`, goods the numéraire."
price_index(ρ, p) = ((1 - p.γ)^p.σ + p.γ^p.σ * ρ^(1 - p.σ))^(1 / (1 - p.σ))

"Log indirect utility of spending `c` at rent `ρ`, split optimally between goods and housing services."
indirect_utility(c, ρ, p) = log(c / price_index(ρ, p))

"""
Cash on hand from total wealth: interest on net bonds `wealth − q·h` (at the mortgage rate when
negative), labour income, the owner's rental value net of maintenance and depreciation, and any
one-off transfer the env carries.
"""
function cash_on_hand(wealth, h, income, env, p)
    net_bond = wealth - env.q * h
    interest = net_bond * (net_bond >= 0 ? p.r : p.r_m)
    return wealth + interest + income + env.ρ * h - (env.ρ * p.χ + p.δ) * h + env.transfer
end


# Household block #
#-----------------#

"""
The BGLV household block. `ConsumptionSavings` carries consumption and mass by cash on hand and
tenure, the cross-section the consumption responses are read from.
"""
function bglv_household(p = bglv_params)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :income => Discrete(p.z_grid),
        :h      => Discrete(p.h_sizes),
    )

    price   = AssetPriceChangeStage(layout; holdings_axis = :h)
    sell    = SellHomeStage(layout; axis = :h)
    buy     = BuyHomeStage(layout; axis = :h)
    income  = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, h, income, env) -> cash_on_hand(wealth, h, income, env, p))
    savings = with_moments(
        ConsumptionSavingsStage(layout; β = p.β, axis = :wealth, utility = (; c, env) -> indirect_utility(c, env.ρ, p));
        C           = at_start(consumption()),
        C_by_tenure = at_start(consumption(); by = (:wealth, :h)),
        N_by_tenure = at_start(1.0; by = (:wealth, :h)))
    shock   = MarkovStage(layout; axis = :income, transition_matrix = p.P_z')

    hh = price ∘ sell ∘ buy ∘ income ∘ savings ∘ shock
    return moments_at_end(hh; mean_wealth = :wealth, mean_house = :h,
                          own_rate = (; h) -> Float64(h > 0))
end

"The env at house price `q` after `q_last`, rent moving with the price, and a one-off `transfer`."
bglv_env(q = bglv_params.q, p = bglv_params; q_last = q, transfer = 0.0) =
    (; q, q_last, ρ = p.rent_price * q, transfer)

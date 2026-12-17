###############################################################
# Díaz and Luengo-Prado (2008) — rent or own, with a down      #
# payment and transaction costs                                #
###############################################################

# A household with idiosyncratic income risk holds a net financial position `a`
# (negative is a mortgage) and a tenure `h` (0 = renter, else the size of the
# owned home). Each period it chooses to keep its tenure, sell and rent, or buy
# a home of either size. Buying pays the price `q·h` plus a buying cost `φ_b·q·h`
# ONCE, financed by a mortgage up to `(1 − θ)·q·h`, so the down payment `θ·q·h`
# must come out of wealth; selling returns the house value net of a selling cost
# `φ_s·q·h`. Owners pay maintenance `δ·q·h` and mortgage interest `r_m > r`;
# renters pay rent `R·s_rent`. Because the price is charged once, the per-period
# cost of owning — foregone return on equity, mortgage interest, maintenance and
# the amortised transaction costs — differs across owners by their leverage.
#
# The one-time charge is the auxiliary-choice-axis pattern of
# `vintage_replacement`: the decision rides a transient `:tenure_choice` axis, so
# the trade can read both the old tenure and the new one.
#
#   IncomeShock ∘ Receipt ∘ Choose ∘ DownPayment ∘ Trade ∘ SetTenure ∘ Forget ∘ Upkeep ∘ Savings ∘ Collateral
#
# `IncomeShock` — `MarkovStage(:income)`.
# `Receipt`     — `WealthChangeStage(:wealth)`: `a ↦ (1 + r)·a + w·y` for savers, `(1 + r_m)·a + w·y`
#                 for borrowers.
# `Choose`      — `ArgmaxStage(:tenure_choice)`: grows the choice axis 1 → n_h, the target tenure
#                 index (equal to the current one = keep); reward 0.
# `DownPayment` — `BorrowingConstraintStage`: a purchase is infeasible unless cash on hand after
#                 the trade covers the new home's collateral floor plus its upkeep, i.e. unless the
#                 household can make the down payment.
# `Trade`       — `WealthChangeStage(:wealth)`: on a change of tenure, credit the sale of the old
#                 home net of the selling cost and debit the price and buying cost of the new one.
# `SetTenure`   — `WealthChangeStage(:h)`: commit the target tenure.
# `Forget`      — `ForgetfulSumStage(:tenure_choice)`.
# `Upkeep`      — `WealthChangeStage(:wealth)`: owners pay maintenance, renters pay rent.
# `Savings`     — `ConsumptionSavingsStage(:wealth)`: pick `a'`; utility is CRRA over the
#                 Cobb–Douglas composite of `c` and the housing service (`h` owned, `s_rent` rented).
# `Collateral`  — `BorrowingConstraintStage`: end-of-period `a' ≥ −(1 − θ)·q·h` (renters `a' ≥ 0`).
#
# Prices are exogenous (partial equilibrium): one `solve_steady_state_given_env!`.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct DiazLuengoPradoParams
    β      :: Float64 = 0.93
    σ      :: Float64 = 2.0                      # CRRA over the consumption–housing composite
    ξ      :: Float64 = 0.2                      # Cobb–Douglas housing-service weight
    r      :: Float64 = 0.03                     # return on savings
    r_m    :: Float64 = 0.05                     # mortgage rate
    w      :: Float64 = 1.0
    q      :: Float64 = 1.0                      # house price per unit of size
    θ      :: Float64 = 0.20                     # down-payment share
    φ_b    :: Float64 = 0.02                     # buying cost, share of the price
    φ_s    :: Float64 = 0.06                     # selling cost, share of the price
    δ      :: Float64 = 0.015                    # maintenance, share of the price per period
    R      :: Float64 = 0.05                     # rent per unit of rented service
    s_rent :: Float64 = 1.5                      # rented service flow
    c_min  :: Float64 = 0.05                     # consumption a buyer must have left after the trade
    h_sizes :: Vector{Float64} = [0.0, 2.0, 4.0] # index 1 = renter, 2–3 owned sizes
    y_grid :: Vector{Float64} = [0.5, 1.0, 1.6]
    P_y    :: Matrix{Float64} = [0.80 0.15 0.05;
                                 0.10 0.80 0.10;
                                 0.05 0.15 0.80]
    da_neg :: Float64 = 0.2                      # step of the borrowing segment of the wealth grid
    N_pos  :: Int     = 80
    a_max  :: Float64 = 30.0
end

Base.Broadcast.broadcastable(p::DiazLuengoPradoParams) = Ref(p)

const diaz_luengo_prado_params = DiazLuengoPradoParams()


# Grid, floors and cash flows (plain data) #
#------------------------------------------#

"Collateral floor on end-of-period wealth: a mortgage of at most `(1 − θ)` of the home's value."
collateral_floor(h, p) = -(1 - p.θ) * p.q * h

"""
Wealth grid: a linear borrowing segment from the deepest collateral floor to 0 (step `da_neg`, so
every size's floor is a node) glued to a log-spaced saving segment on `[0, a_max]`.
"""
function dlp_wealth_grid(p = diaz_luengo_prado_params)
    a_min = collateral_floor(maximum(p.h_sizes), p)
    neg   = collect(range(a_min, 0.0; length = round(Int, -a_min / p.da_neg) + 1))[1:end-1]
    pos   = collect(axisvalues(GriddedContinuous(0.0, p.a_max, p.N_pos; spacing = :log)))
    return GriddedContinuous(vcat(neg, pos))
end

"Net cash from moving tenure `h → h′`: the old home sold net of `φ_s`, the new one bought with `φ_b`."
trade_cash(h, h′, p) = h′ == h ? 0.0 : (1 - p.φ_s) * p.q * h - (1 + p.φ_b) * p.q * h′

"Per-period housing outlay: maintenance for an owner, rent for a renter."
upkeep(h, p) = h > 0 ? p.δ * p.q * h : p.R * p.s_rent

"""
Wealth after upkeep, held at least `c_min` above the collateral floor so that every cell keeps a
feasible consumption choice. The bound binds only on cells no household reaches (a renter in debt,
an owner below its own floor).
"""
after_upkeep(a, h, p) = max(a - upkeep(h, p), collateral_floor(h, p) + p.c_min)


# Utility #
#---------#

"CRRA over the composite `c^(1−ξ)·s^ξ`, with service `s = h` for an owner and `s_rent` for a renter."
function u_tenure(c, h, p)
    s = h > 0 ? h : p.s_rent
    return u_crra(c^(1 - p.ξ) * s^p.ξ, Val(p.σ))
end


# Household chain assembly #
#--------------------------#

"""
The block's layout with the tenure-choice axis at `n_choice` levels: 1 outside the choice, one per
tenure inside it.
"""
dlp_layout(p = diaz_luengo_prado_params, n_choice = 1) =
    GriddedLayout(:wealth => dlp_wealth_grid(p),
                  :h      => GriddedContinuous(p.h_sizes),
                  :income => Discrete(p.y_grid),
                  :tenure_choice => Discrete(collect(1:n_choice)))

"""
Build the rent-or-own block
`IncomeShock ∘ Receipt ∘ Choose ∘ DownPayment ∘ Trade ∘ SetTenure ∘ Forget ∘ Upkeep ∘ Savings ∘ Collateral`,
with `mean_wealth`, `own_rate`, `mean_house` and `mean_mortgage` attached at the end of the period,
beside the total and owner masses by `(wealth, h)` and by `income`. `DownPayment` reports, on the
distribution leaving the choice and by `(wealth, h, income)` with wealth as cash on hand, the mass
that `buying` (a renter choosing to own), `moving` (any change of tenure) and `choosing` (all mass),
so their ratios are the choice shares per cell.
"""
function diaz_luengo_prado_household(p = diaz_luengo_prado_params)
    n_h    = length(p.h_sizes)
    layout = dlp_layout(p)
    full   = dlp_layout(p, n_h)
    target(k) = p.h_sizes[Int(k)]

    shock   = MarkovStage(layout; axis = :income, transition_matrix = p.P_y')
    receipt = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, income, env) ->
            (1 + (wealth < 0 ? env.r_m : env.r)) * wealth + env.w * income)
    choose  = ArgmaxStage(layout, full; axis = :tenure_choice, reward = zeros(n_h, 1))
    downpay = BorrowingConstraintStage(full;
        infeasible = (; wealth, h, tenure_choice) -> (h′ = target(tenure_choice);
            h′ != h && h′ > 0 &&
            wealth + trade_cash(h, h′, p) - upkeep(h′, p) < collateral_floor(h′, p) + p.c_min))
    cell = (:wealth, :h, :income)
    downpay = with_moments(downpay;
        buying   = at_start((; h, tenure_choice) -> h == 0 && target(tenure_choice) > 0 ? 1.0 : 0.0; by = cell),
        moving   = at_start((; h, tenure_choice) -> target(tenure_choice) != h ? 1.0 : 0.0; by = cell),
        choosing = at_start(1.0; by = cell))
    trade   = WealthChangeStage(full; axis = :wealth,
        wealth_post = (; wealth, h, tenure_choice) -> wealth + trade_cash(h, target(tenure_choice), p))
    settle  = WealthChangeStage(full; axis = :h,
        wealth_post = (; tenure_choice) -> target(tenure_choice))
    forget  = ForgetfulSumStage(full; axis = :tenure_choice)
    keep_up = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, h) -> after_upkeep(wealth, h, p))
    savings = ConsumptionSavingsStage(layout; β = p.β,
        utility = (; c, h) -> u_tenure(c, h, p))
    collat  = BorrowingConstraintStage(layout;
        infeasible = (; wealth, h) -> wealth < collateral_floor(h, p) - 1e-9)

    hh = shock ∘ receipt ∘ choose ∘ downpay ∘ trade ∘ settle ∘ forget ∘ keep_up ∘ savings ∘ collat
    return with_moments(hh;
        mean_wealth          = at_end(:wealth),
        mean_house           = at_end(:h),
        own_rate             = at_end((; h) -> h > 0 ? 1.0 : 0.0),
        mean_mortgage        = at_end((; wealth) -> max(-wealth, 0.0)),
        mass_by_wealth_h     = at_end(1.0; by = (:wealth, :h)),
        own_mass_by_wealth_h = at_end((; h) -> h > 0 ? 1.0 : 0.0; by = (:wealth, :h)),
        mass_by_income       = at_end(1.0; by = :income),
        own_mass_by_income   = at_end((; h) -> h > 0 ? 1.0 : 0.0; by = :income))
end


# Exogenous prices (partial equilibrium) #
#----------------------------------------#

"Exogenous env: saving and mortgage rates and the wage (no market to clear)."
diaz_luengo_prado_env(p = diaz_luengo_prado_params) = (; r = p.r, r_m = p.r_m, w = p.w)

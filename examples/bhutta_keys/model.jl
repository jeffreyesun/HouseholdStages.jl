######################################################################
# Bhutta and Keys (2016) — equity extraction by cash-out refinancing   #
######################################################################
#
# A homeowner holds liquid wealth `a`, a mortgage balance `m` locked at the contract rate `r_lock`,
# and a house whose price `hp` moves with a house-price shock; the market mortgage rate `r_mkt` and
# labour income move too. Each period the household may refinance into any balance `m'` at the
# current market rate, paying a fixed cost `κ`: a cash-out refinance (`m' > m`) extracts equity, and
# is allowed only while `m'/hp ≤ θ_ltv`. Every loan amortises a share `φ` a period, so balances run
# down and a household that wants to stay indebted must take equity out again. Rising house prices loosen that cap and falling market rates
# make the new loan cheaper, so equity extraction rises with house prices and when rates fall.
#
# It is `examples/mortgage_refinancing` with the contract rate tracked: the choice axis carries
# "keep" beside the new balances, and a refinance resets the locked rate to the market rate.
#
#     IncomeShock ∘ RateShock ∘ HousePriceShock ∘ Receipt
#       ∘ [ Choose ∘ Gate ∘ Pay ∘ SetMortgage ∘ SetRate ∘ Forget ] ∘ ConsumptionSavings
#
# `IncomeShock`, `RateShock`, `HousePriceShock` — `MarkovStage`s on `:income`, `:mkt`, `:hp`.
# `Receipt`     — `WealthChangeStage`: cash on hand `(1+r_a)·a + y`.
# `Choose`      — `ArgmaxStage` onto the auxiliary `:refi` axis: 0 keeps the loan, k refinances into
#                 balance `m_k` at the market rate. Grows the singleton axis 1 → K+1.
# `Gate`        — `BorrowingConstraintStage`: a cash-out beyond `θ_ltv·hp`, or any choice whose payment
#                 would leave less than `ε` of liquid wealth, is infeasible.
# `Pay`         — `WealthChangeStage`: keeping pays `(r_lock + φ)·m`; refinancing receives `m_k − m`
#                 and pays `κ` and `(r_mkt + φ)·m_k`.
# `SetMortgage` — `WealthChangeStage(:mortgage)`: `m ← (1−φ)·m_k`, the balance after amortisation.
# `SetRate`     — `WealthChangeStage(:lock)`: `r_lock ← r_mkt` on a refinance.
# `Forget`      — `ForgetfulSumStage(:refi)`.
# `ConsumptionSavings` — `ConsumptionSavingsStage`: CRRA consumption, liquid wealth `a' ≥ 0`.
#
# Prices are exogenous processes: partial equilibrium.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct BhuttaKeysParams
    β       :: Float64 = 0.93
    σ       :: Float64 = 2.0
    r_a     :: Float64 = 0.02                         # liquid return
    κ       :: Float64 = 0.05                         # fixed refinancing cost
    θ_ltv   :: Float64 = 0.60                         # loan-to-value cap on cash-out
    φ       :: Float64 = 0.05                         # share of the balance amortised each period
    ε       :: Float64 = 0.02                         # least liquid wealth a payment must leave
    y_grid  :: Vector{Float64} = [0.7, 1.3]
    P_y     :: Matrix{Float64} = [0.85 0.15; 0.15 0.85]
    r_grid  :: Vector{Float64} = [0.03, 0.05, 0.07]   # market mortgage rates
    P_r     :: Matrix{Float64} = [0.85 0.15 0.00; 0.10 0.80 0.10; 0.00 0.15 0.85]
    hp_grid :: Vector{Float64} = [3.0, 4.0, 5.0]      # house prices
    P_hp    :: Matrix{Float64} = [0.85 0.15 0.00; 0.10 0.80 0.10; 0.00 0.15 0.85]
    m_grid  :: Vector{Float64} = collect(0.0:0.5:3.0) # mortgage balances
    N_a     :: Int     = 50
    a_max   :: Float64 = 10.0
end

Base.Broadcast.broadcastable(p::BhuttaKeysParams) = Ref(p)

const bhutta_keys_params = BhuttaKeysParams()


# Cash flows as plain functions #
#-------------------------------#

"The balance after choice `refi`: the old balance on 0, `m_k` on `k`."
new_balance(refi, m, p = bhutta_keys_params) = refi == 0 ? m : p.m_grid[refi]

"Whether choice `refi` extracts equity, refinancing into a larger balance than `m`."
is_cash_out(refi, m, p = bhutta_keys_params) = refi > 0 && p.m_grid[refi] > m

"""
Net cash this period: interest at the locked rate and amortisation on a kept loan, or the principal
change less `κ`, interest at the market rate and amortisation on a new one.
"""
cash_flow(refi, m, lock, mkt, p = bhutta_keys_params) =
    refi == 0 ? -(lock + p.φ) * m : (p.m_grid[refi] - m) - p.κ - (mkt + p.φ) * p.m_grid[refi]

"Whether choice `refi` is ruled out: a cash-out beyond the LTV cap, or a payment that would leave less than `ε`."
ruled_out(refi, wealth, m, lock, mkt, hp, p = bhutta_keys_params) =
    (is_cash_out(refi, m, p) && p.m_grid[refi] > p.θ_ltv * hp) || wealth + cash_flow(refi, m, lock, mkt, p) < p.ε


# Household block #
#-----------------#

"""
Build the Bhutta–Keys refinancing block via an auxiliary `:refi` choice axis. The choice leaf reports
the refinancing and cash-out masses and the equity extracted, by house price and by the pair of
locked and market rates.
"""
function bhutta_keys_household(p = bhutta_keys_params)
    K = length(p.m_grid)
    axes_base = (:wealth   => GriddedContinuous(range(0.0, p.a_max; length = p.N_a)),
                 :mortgage => GriddedContinuous(p.m_grid),
                 :lock     => GriddedContinuous(p.r_grid),
                 :mkt      => Discrete(p.r_grid),
                 :hp       => Discrete(p.hp_grid),
                 :income   => Discrete(p.y_grid))
    layout = GriddedLayout(axes_base..., :refi => Discrete([0]))
    full   = GriddedLayout(axes_base..., :refi => Discrete(collect(0:K)))

    shock_y = MarkovStage(layout; axis = :income, transition_matrix = p.P_y')
    shock_r = MarkovStage(layout; axis = :mkt,    transition_matrix = p.P_r')
    shock_h = MarkovStage(layout; axis = :hp,     transition_matrix = p.P_hp')
    receipt = WealthChangeStage(layout; wealth_post = (; wealth, income) -> (1 + p.r_a) * wealth + income)
    choose  = with_moments(ArgmaxStage(layout, full; axis = :refi, reward = zeros(K + 1, 1));
        refinancing = at_end((; refi) -> refi > 0 ? 1.0 : 0.0; by = (:lock, :mkt)),
        facing      = at_end((; refi) -> 1.0; by = (:lock, :mkt)),
        cash_out    = at_end((; refi, mortgage) -> is_cash_out(refi, mortgage, p) ? 1.0 : 0.0; by = :hp),
        owners      = at_end((; refi) -> 1.0; by = :hp),
        extracted   = at_end((; refi, mortgage) -> max(new_balance(refi, mortgage, p) - mortgage, 0.0); by = :hp),
        cash_out_by_rates = at_end((; refi, mortgage) -> is_cash_out(refi, mortgage, p) ? 1.0 : 0.0; by = (:lock, :mkt)))
    gate    = BorrowingConstraintStage(full;
        infeasible = (; wealth, refi, mortgage, lock, mkt, hp) -> ruled_out(refi, wealth, mortgage, lock, mkt, hp, p))
    pay     = WealthChangeStage(full;
        wealth_post = (; wealth, refi, mortgage, lock, mkt) -> wealth + cash_flow(refi, mortgage, lock, mkt, p))
    setm    = WealthChangeStage(full; axis = :mortgage,
        wealth_post = (; refi, mortgage) -> (1 - p.φ) * new_balance(refi, mortgage, p))
    setrate = WealthChangeStage(full; axis = :lock,
        wealth_post = (; refi, lock, mkt) -> refi == 0 ? lock : mkt)
    forget  = ForgetfulSumStage(full; axis = :refi)
    savings = ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)))

    hh = shock_y ∘ shock_r ∘ shock_h ∘ receipt ∘ choose ∘ gate ∘ pay ∘ setm ∘ setrate ∘ forget ∘ savings
    return moments_at_end(hh;
        mean_wealth   = :wealth,
        mean_mortgage = :mortgage,
        mean_lock     = :lock)
end

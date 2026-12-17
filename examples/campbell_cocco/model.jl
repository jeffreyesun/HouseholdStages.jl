####################################################################
# Campbell and Cocco (2015) — pay, prepay or default on a mortgage #
####################################################################

# A homeowner carries a long-term amortising mortgage balance `m` beside liquid wealth `a`, under
# income risk and house-price risk. Each period it chooses to PAY (interest plus amortisation, the
# balance falls by `amort·m`), to PREPAY (retire the whole balance from liquid wealth) or to DEFAULT
# (walk away: the balance is cleared, the home is lost, a utility penalty `χ` is paid and the
# household rents from then on at `ρ` per unit of house value). An outright owner pays no rent, so
# keeping the home is worth the rent it saves; when house prices fall, rent falls with them and a
# high balance becomes a liability worth walking away from: default is double-triggered by negative
# equity and a bad income draw. Households die at rate `δ` and are replaced by newborn owners
# holding a fresh mortgage, which gives the cross-section of balances a stationary distribution.
#
# Household block, in time order:
#
#   IncomeShock ∘ HousePriceShock ∘ Receipt ∘ Choose ∘ Gate ∘ Stigma ∘ Pay ∘ SetMortgage ∘ SetTenure ∘ Forget
#     ∘ ConsumptionSavings ∘ Exit ∘ Entry
#
# `Choose` puts the action on an auxiliary `:action` axis, so `Pay` can read the action beside the
# old balance; `SetMortgage` and `SetTenure` then commit the action's consequences and `Forget`
# collapses the action axis.

using HouseholdStages
using LinearAlgebra


# Parameters #
#------------#

@kwdef struct CampbellCoccoParams
    β     :: Float64 = 0.95
    σ     :: Float64 = 2.0
    r_a   :: Float64 = 0.02                         # return on liquid wealth
    r_m   :: Float64 = 0.05                         # mortgage rate (fixed: pricing is the caller's)
    amort :: Float64 = 0.05                         # share of the balance repaid each period
    ρ     :: Float64 = 0.06                         # rent per unit of house value
    χ     :: Float64 = 2.0                          # utility penalty on default
    δ     :: Float64 = 0.03                         # death hazard
    ltv0  :: Float64 = 0.90                         # loan-to-value at origination
    y_grid  :: Vector{Float64} = [0.5, 1.0, 1.5]
    P_y     :: Matrix{Float64} = [0.80 0.15 0.05;
                                  0.10 0.80 0.10;
                                  0.05 0.15 0.80]
    hp_grid :: Vector{Float64} = [2.0, 3.0, 4.0]    # house value: bust / normal / boom
    P_hp    :: Matrix{Float64} = [0.85 0.15 0.00;
                                  0.075 0.85 0.075;
                                  0.00 0.15 0.85]
    m_grid  :: Vector{Float64} = collect(range(0.0, 3.0; length = 11))
    N_a   :: Int     = 50
    a_max :: Float64 = 30.0
end

Base.Broadcast.broadcastable(p::CampbellCoccoParams) = Ref(p)

const campbell_cocco_params = CampbellCoccoParams()

const PAY, PREPAY, DEFAULT = 1, 2, 3
const RENTER, OWNER = 0.0, 1.0

"Stationary distribution of a row-stochastic matrix `P`: the left unit eigenvector, normalised."
function ergodic_distribution(P::AbstractMatrix)
    vals, vecs = eigen(collect(P'))
    π = real.(vecs[:, argmin(abs.(vals .- 1))])
    return π ./ sum(π)
end


# Budget pieces #
#---------------#

"The cash an action takes out of liquid wealth this period."
function outlay(action, mortgage, tenure, hp, p)
    tenure == RENTER  && return p.ρ * hp
    action == PAY     && return (p.r_m + p.amort) * mortgage
    action == PREPAY  && return (1 + p.r_m) * mortgage
    return p.ρ * hp                                   # default: the household rents this period
end

"The balance an action leaves."
next_mortgage(action, mortgage, tenure, p) =
    tenure == OWNER && action == PAY ? (1 - p.amort) * mortgage : 0.0

"Whether an action is ruled out: only an owner with a balance can prepay or default, and nobody may pay below `floor`."
function ruled_out(action, wealth, mortgage, tenure, hp, floor, p)
    no_loan = tenure == RENTER || mortgage == 0.0
    no_loan && action != PAY && return true
    return action != DEFAULT && wealth - outlay(action, mortgage, tenure, hp, p) < floor
end


# Household chain assembly #
#--------------------------#

"""
Build the pay / prepay / default block. Newborn owners enter at zero liquid wealth with a mortgage of
`ltv0` times the mean house value, mass `δ` each period. Moments read on the action axis just after the
choice: the mass choosing each action and the mass of mortgagors by house-price state, and the same
for underwater loans by income state.
"""
function campbell_cocco_household(p = campbell_cocco_params)
    base = (:wealth   => GriddedContinuous(0.0, p.a_max, p.N_a; spacing = :log),
            :mortgage => GriddedContinuous(p.m_grid),
            :tenure   => GriddedContinuous([RENTER, OWNER]),
            :income   => Discrete(p.y_grid),
            :hp       => Discrete(p.hp_grid))
    layout = GriddedLayout(base..., :action => Discrete([PAY]),                   :exiting => Discrete([0]))
    full   = GriddedLayout(base..., :action => Discrete([PAY, PREPAY, DEFAULT]),  :exiting => Discrete([0]))
    floor  = axis_grid(layout, :wealth)[2]           # the poorest cash on hand that leaves positive consumption

    π_y, π_hp = ergodic_distribution(p.P_y), ergodic_distribution(p.P_hp)
    m0 = p.ltv0 * sum(π_hp .* p.hp_grid)
    newborns = zeros(layout_size(layout))
    newborns[1, argmin(abs.(p.m_grid .- m0)), 2, :, :, 1, 1] .= p.δ .* π_y .* π_hp'

    shock_y = MarkovStage(layout; axis = :income, transition_matrix = p.P_y')
    shock_h = MarkovStage(layout; axis = :hp,     transition_matrix = p.P_hp')
    receipt = IncomeStage(layout;
        wealth_post = (; wealth, income) -> (1 + p.r_a) * wealth + income)
    choose  = ArgmaxStage(layout, full; axis = :action, reward = zeros(3, 1))
    gate    = BorrowingConstraintStage(full;
        infeasible = (; action, wealth, mortgage, tenure, hp) -> ruled_out(action, wealth, mortgage, tenure, hp, floor, p))
    stigma  = with_moments(UtilityStage(full; utility = (; action) -> action == DEFAULT ? -p.χ : 0.0);
        defaults          = at_start((; action) -> action == DEFAULT ? 1.0 : 0.0; by = :hp),
        prepays           = at_start((; action) -> action == PREPAY  ? 1.0 : 0.0; by = :hp),
        mortgagors        = at_start((; mortgage, tenure) -> tenure == OWNER && mortgage > 0 ? 1.0 : 0.0; by = :hp),
        defaults_under    = at_start((; action, mortgage, hp) -> action == DEFAULT && mortgage > hp ? 1.0 : 0.0; by = :income),
        mortgagors_under  = at_start((; mortgage, tenure, hp) -> tenure == OWNER && mortgage > hp ? 1.0 : 0.0; by = :income))
    pay     = WealthChangeStage(full; axis = :wealth,
        wealth_post = (; action, wealth, mortgage, tenure, hp) -> wealth - outlay(action, mortgage, tenure, hp, p))
    setm    = WealthChangeStage(full; axis = :mortgage,
        wealth_post = (; action, mortgage, tenure) -> next_mortgage(action, mortgage, tenure, p))
    sett    = WealthChangeStage(full; axis = :tenure,
        wealth_post = (; action, tenure) -> action == DEFAULT ? RENTER : tenure)
    forget  = ForgetfulSumStage(full; axis = :action)
    savings = ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)))
    exit    = ExogenousExit(layout; survival = 1 - p.δ, bequest = 0.0)
    entry   = EntryStage(layout; entry = newborns)

    hh = shock_y ∘ shock_h ∘ receipt ∘ choose ∘ gate ∘ stigma ∘ pay ∘ setm ∘ sett ∘ forget ∘
         savings ∘ exit ∘ entry
    return moments_at_end(hh;
        mean_wealth   = :wealth,
        mean_mortgage = :mortgage,
        owners        = :tenure)
end

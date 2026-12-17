#####################################################
# Lucas and Stokey (1987) — cash goods, credit goods #
#####################################################

# A household consumes two goods each period. Money earns no interest, so a unit of the cash good
# `c₁` costs `1 + i` units of the credit good `c₂`, `i = (1 + r)(1 + π) − 1` the nominal rate:
# inflation taxes the cash good only. The cash constraint binds (no household holds idle money while
# `i > 0`), so money demand equals the cash good, `m = c₁`. The cash good is chosen after the
# period's income draw and its cost charged against current cash on hand, so money is not a state
# and the paper's cash-in-advance timing reduces to the static relative price `1 + i`.
#
# Household block (time order), exported stages only:
#
#   MarkovStage(:income) ∘ IncomeStage ∘ ArgmaxStage(:cash) ∘ WealthChangeStage
#     ∘ UtilityStage ∘ ForgetfulSumStage(:cash) ∘ ConsumptionSavingsStage
#
# `ArgmaxStage(:cash)` picks the cash good `c₁` onto the auxiliary `:cash` axis (an index into a
# log-spaced grid of cash-good levels), ruling out a level whose cost `(1 + i)·c₁` leaves less than
# the floor `ε` of cash on hand; `WealthChangeStage` debits that cost; `UtilityStage` pays `α·u(c₁)`; `ForgetfulSumStage` collapses `:cash`; and the savings
# choice splits what is left between the credit good `c₂` (utility `(1 − α)·u(c₂)`) and bonds.
# The real return `r` and the wage are fixed (partial equilibrium); the inflation rate `π` is a
# parameter, and the driver compares steady states across it.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct LucasStokeyParams
    β  :: Float64 = 0.95
    σ  :: Float64 = 1.0                      # CRRA on each good (log)
    α  :: Float64 = 0.5                      # weight on the cash good
    r  :: Float64 = 0.02                     # real return on bonds, < 1/β − 1
    π  :: Float64 = 0.0                      # inflation rate (= money growth in a steady state)
    w  :: Float64 = 1.0
    ε  :: Float64 = 1e-3                     # floor on cash on hand left for the credit good
    y_grid :: Vector{Float64} = [0.5, 1.0, 1.5]
    P_y    :: Matrix{Float64} = [0.75 0.20 0.05;
                                 0.15 0.70 0.15;
                                 0.05 0.20 0.75]
    N_a   :: Int     = 80                    # bond grid
    a_max :: Float64 = 20.0
    N_c   :: Int     = 120                   # cash-good grid
    c_min :: Float64 = 0.02
    c_max :: Float64 = 3.0
end

Base.Broadcast.broadcastable(p::LucasStokeyParams) = Ref(p)

const lucas_stokey_params = LucasStokeyParams()

"Nominal interest rate `i = (1 + r)(1 + π) − 1`, the price of the cash good less one."
nominal_rate(p) = (1 + p.r) * (1 + p.π) - 1


# Household chain assembly #
#--------------------------#

"""
Build the cash-credit block
`MarkovStage(:income) ∘ IncomeStage ∘ ArgmaxStage(:cash) ∘ WealthChangeStage ∘ UtilityStage
∘ ForgetfulSumStage(:cash) ∘ ConsumptionSavingsStage`. Attaches the mean cash good `C1`, the mean
credit good `C2` and mean bond holdings `A`.
"""
function lucas_stokey_household(p = lucas_stokey_params)
    i      = nominal_rate(p)
    c_grid = exp.(range(log(p.c_min), log(p.c_max); length = p.N_c))
    axes_base = (:wealth => GriddedContinuous(0.0, p.a_max, p.N_a; spacing = :log),
                 :income => Discrete(p.y_grid))
    layout = GriddedLayout(axes_base..., :cash => Discrete([1]))                   # outside the choice: singleton
    full   = GriddedLayout(axes_base..., :cash => Discrete(collect(1:p.N_c)))      # one level per cash good
    c1(cash) = c_grid[Int(cash)]

    shock    = MarkovStage(layout; axis = :income, transition_matrix = p.P_y')
    receipt  = IncomeStage(layout)                                      # a ↦ (1+r)a + w·y
    choose   = ArgmaxStage(layout, full; axis = :cash,                  # c₁ affordable at price 1+i
        reward = (; before, after, wealth) -> (1 + i) * c1(after) <= wealth - p.ε ? 0.0 : -Inf)
    pay      = WealthChangeStage(full; axis = :wealth,                  # x ↦ x − (1+i)·c₁
        wealth_post = (; wealth, cash) -> wealth - (1 + i) * c1(cash))
    cashgood = with_moments(UtilityStage(full; utility = (; cash) -> p.α * u_crra(c1(cash), Val(p.σ)));
        C1 = at_start((; cash) -> c1(cash)))
    forget   = ForgetfulSumStage(full; axis = :cash)
    credit   = with_moments(ConsumptionSavingsStage(layout; β = p.β,    # c₂ = x − (1+i)c₁ − a'
        utility = (; c) -> (1 - p.α) * u_crra(c, Val(p.σ)));
        C2 = at_start(consumption()))

    hh = shock ∘ receipt ∘ choose ∘ pay ∘ cashgood ∘ forget ∘ credit
    return moments_at_end(hh; A = :wealth)
end


# Exogenous prices (partial equilibrium) #
#----------------------------------------#

"Exogenous env: the real return and the wage."
lucas_stokey_env(p = lucas_stokey_params) = (; p.r, p.w)

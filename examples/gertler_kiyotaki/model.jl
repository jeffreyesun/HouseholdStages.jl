####################################################################
# Gertler and Kiyotaki (2010) — banks on islands, interbank market #
####################################################################

# A banker owns net worth `n` and runs a bank on one of two kinds of island: an
# INVESTING island (probability `π_i`, redrawn i.i.d. every period), where loans to
# local firms earn `R_kI`, or a NON-INVESTING island, where they earn `R_kN`. The bank
# funds its assets with its own net worth, with DEPOSITS `d = x_d·n` raised from
# households at `R` BEFORE it learns its island, and with INTERBANK borrowing
# `b = x_b·n` at `R_b` AFTER. Net worth moves by the levered return
#
#     n' = R_n·n,   R_n = R_k^h + (R_k^h − R)·x_d + (R_k^h − R_b)·x_b.
#
# The agency friction: the banker can divert a fraction `θ` of its assets less the
# share `ω` of interbank borrowing that the lending banks can recover, so a balance
# sheet is feasible only if the bank's franchise value covers what it could divert,
#
#     V_h(n)  ≥  θ·(1 + x_d + (1−ω)·x_b)·n,
#
# with `V_h` the value of a banker on island `h`. Each period a banker survives with
# probability `σ`; an exiting banker pays out its net worth, and new bankers enter at the
# startup net worth `n0`. Bankers are risk neutral, so `V_h` is linear in `n` and the
# constraint is a cap on divertable assets per unit of net worth, `V_h/(θ·n)`, one number per
# island. The block takes the two caps from `env`; the caller closes the constraint by reading
# `V_h/n` off the solved `V`, resetting the caps and iterating, as in Gertler–Karadi.
#
# The block, in time order (`∘` runs the left stage first):
#
#     ChooseInterbank ∘ IncentiveGate ∘ Return ∘ ForgetInterbank ∘ ForgetDeposits
#       ∘ Discount ∘ Exit ∘ Entry ∘ ChooseDeposits ∘ IslandDraw
#
# `ChooseInterbank` — `ArgmaxStage` on the auxiliary `:interbank` axis (grows 1 → K_b): with
#                     the island known and deposits in hand, pick interbank borrowing `x_b`.
# `IncentiveGate`   — `BorrowingConstraintStage`: rules out every `(x_d, x_b)` whose
#                     divertable assets exceed the island's cap in `env`.
# `Return`          — `WealthChangeStage` on `:wealth`: `n ↦ R_n·n` at the island's returns.
# `ForgetInterbank`, `ForgetDeposits` — `ForgetfulSumStage`: collapse the two choice axes.
# `Discount`        — `TimeDiscountingStage(β)`.
# `Exit`            — `ExogenousExit`: survive w.p. `σ`, else pay out net worth (`bequest = n`).
# `Entry`           — `EntryStage`: new bankers, mass `1−σ`, at `n0`.
# `ChooseDeposits`  — `ArgmaxStage` on the auxiliary `:deposits` axis (grows 1 → K_d): pick
#                     `x_d` before the island is known, against the expected value over islands.
# `IslandDraw`      — `MarkovStage` on `:island`: the i.i.d. investment-opportunity draw.
#
# Putting the island draw last makes the block start at the interbank choice, so the
# solved `V` is indexed by the island the banker stands on and the deposits it carries:
# `V/n` per island is read straight off it. The returns `R, R_b, R_kI, R_kN` and the
# interbank-market clearing are the caller's (partial equilibrium).

using HouseholdStages


# Parameters #
#------------#

@kwdef struct GertlerKiyotakiParams
    β    :: Float64 = 0.99                    # household discount factor (quarterly), R = 1/β
    σ    :: Float64 = 0.972                   # banker survival probability
    θ    :: Float64 = 0.383                   # divertable fraction of assets
    π_i  :: Float64 = 0.25                    # probability of an investment opportunity
    n0   :: Float64 = 1.0                     # startup net worth of a new banker
    x_d_grid :: Vector{Float64} = collect(0.0:0.05:4.5)    # deposits per unit of net worth
    x_b_grid :: Vector{Float64} = collect(0.0:0.05:1.5)    # interbank borrowing per unit of net worth
    N_n   :: Int     = 61                     # net-worth grid points, log-spaced
    n_min :: Float64 = 0.01
    n_max :: Float64 = 1.0e4                  # far out: banker net worth grows geometrically
end

Base.Broadcast.broadcastable(p::GertlerKiyotakiParams) = Ref(p)

const gertler_kiyotaki_params = GertlerKiyotakiParams()

const INVESTING, NONINVESTING = 1, 2


# Balance-sheet algebra (plain arithmetic on one balance sheet) #
#---------------------------------------------------------------#

"Return on the island's loans: `R_kI` on an investing island, `R_kN` elsewhere."
loan_return(island, env) = island == INVESTING ? env.R_kI : env.R_kN

"Gross return on net worth `R_n` of the balance sheet `(x_d, x_b)` on `island`."
networth_return(island, x_d, x_b, env) =
    (R_k = loan_return(island, env);
     R_k + (R_k - env.R) * x_d + (R_k - env.R_b) * x_b)

"Divertable assets per unit of net worth: all loans less the recoverable share `ω` of interbank funding."
divertable(x_d, x_b, env) = 1 + x_d + (1 - env.ω) * x_b

"Whether the balance sheet `(x_d, x_b)` on `island` diverts more than the island's cap `env.cap` allows."
violates_incentive(island, x_d, x_b, env) = divertable(x_d, x_b, env) > env.cap[island]


# Layout #
#--------#

"""
The bank layout over `(:wealth, :island, :deposits, :interbank, :exiting)` with the two
choice axes at `K_d` and `K_b` levels (each level an index into its grid; 1 when collapsed).
"""
gertler_kiyotaki_layout(p, K_d, K_b) = GriddedLayout(
    :wealth    => GriddedContinuous(p.n_min, p.n_max, p.N_n; spacing = :log),
    :island    => Discrete([INVESTING, NONINVESTING]),
    :deposits  => Discrete(collect(1:K_d)),
    :interbank => Discrete(collect(1:K_b)),
    :exiting   => Discrete([0]))

"Net-worth grid node nearest `n0`, where new bankers enter; returns `(index, net worth)`."
function startup_node(p)
    grid = axis_grid(gertler_kiyotaki_layout(p, 1, 1), :wealth)
    i = argmin(abs.(grid .- p.n0))
    return (i, grid[i])
end


# Bank chain assembly #
#---------------------#

"""
Build the island-bank block
`ChooseInterbank ∘ IncentiveGate ∘ Return ∘ ForgetInterbank ∘ ForgetDeposits ∘ Discount ∘ Exit
∘ Entry ∘ ChooseDeposits ∘ IslandDraw`. Moments are read by island at the start of `Return`,
where both funding choices are live: the mass of banks and their summed leverage (loans per unit
of net worth), deposit ratio and interbank-borrowing ratio.
"""
function gertler_kiyotaki_firm(p = gertler_kiyotaki_params)
    K_d, K_b = length(p.x_d_grid), length(p.x_b_grid)
    carried = gertler_kiyotaki_layout(p, K_d, 1)       # deposits held, interbank not yet chosen
    full    = gertler_kiyotaki_layout(p, K_d, K_b)     # both funding choices live
    bare    = gertler_kiyotaki_layout(p, 1, 1)         # between periods: no balance sheet

    x_d(d) = p.x_d_grid[Int(d)]
    x_b(b) = p.x_b_grid[Int(b)]

    choose_interbank = ArgmaxStage(carried, full; axis = :interbank, reward = zeros(K_b, 1))
    gate = BorrowingConstraintStage(full;
        infeasible = (; island, deposits, interbank, env) ->
            violates_incentive(island, x_d(deposits), x_b(interbank), env))
    ret = WealthChangeStage(full; axis = :wealth,
        wealth_post = (; wealth, island, deposits, interbank, env) ->
            networth_return(island, x_d(deposits), x_b(interbank), env) * wealth)
    ret = with_moments(ret;
        banks     = at_start(1.0; by = :island),
        leverage  = at_start((; deposits, interbank) -> 1 + x_d(deposits) + x_b(interbank); by = :island),
        deposits  = at_start((; deposits) -> x_d(deposits); by = :island),
        interbank = at_start((; interbank) -> x_b(interbank); by = :island))
    forget_interbank = ForgetfulSumStage(full; axis = :interbank)
    forget_deposits  = ForgetfulSumStage(carried; axis = :deposits)
    discount = TimeDiscountingStage(bare; β = p.β)
    exit     = ExogenousExit(bare; survival = p.σ, bequest = (; wealth) -> wealth)
    entry    = EntryStage(bare; entry = startup_inflow(p))
    choose_deposits = ArgmaxStage(bare, carried; axis = :deposits, reward = zeros(K_d, 1))
    island_draw = MarkovStage(carried; axis = :island, transition_matrix = island_matrix(p)')

    bank = choose_interbank ∘ gate ∘ ret ∘ forget_interbank ∘ forget_deposits ∘
           discount ∘ exit ∘ entry ∘ choose_deposits ∘ island_draw
    return moments_at_end(bank; networth = :wealth)
end

"The i.i.d. island draw `P[from, to]`: an investment opportunity w.p. `π_i` whatever the island today."
island_matrix(p) = [p.π_i 1 - p.π_i;
                    p.π_i 1 - p.π_i]

"New bankers: mass `1−σ` at the startup net worth `n0`, replacing the exiters one for one."
function startup_inflow(p)
    g = zeros(layout_size(gertler_kiyotaki_layout(p, 1, 1)))
    g[first(startup_node(p)), INVESTING, 1, 1, 1] = 1 - p.σ
    return g
end


# Prices (plain data, partial equilibrium) #
#------------------------------------------#

"""
The caller's returns: deposit rate `R = 1/β`, interbank rate `R_b`, loan returns `R_kI, R_kN`,
the interbank recovery share `ω`, and the caps `cap = [investing, non-investing]` on divertable
assets per unit of net worth, `V_h/(θ·n)`; the default caps are those of a bank worth its net
worth, `1/θ`. `frictionless` is the Gertler–Karadi limit: `ω = 1` and every return equal to
`R_b`, a spread of 100 basis points a year over deposits. Otherwise the interbank market is
frictional (`ω = 0.5`): the non-investing island's loans earn the interbank rate, 80 basis
points a year over deposits, and the investing island's loans 160, so the expected spread
stays at 100.
"""
function gertler_kiyotaki_env(p = gertler_kiyotaki_params; frictionless::Bool, cap = fill(1 / p.θ, 2))
    R   = 1 / p.β
    frictionless && return (; R, R_b = R + 0.0025, R_kI = R + 0.0025, R_kN = R + 0.0025, ω = 1.0, cap)
    return (; R, R_b = R + 0.0020, R_kI = R + 0.0040, R_kN = R + 0.0020, ω = 0.5, cap)
end

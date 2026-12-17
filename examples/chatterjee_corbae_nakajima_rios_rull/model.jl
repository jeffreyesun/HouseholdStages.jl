###########################################################################
# Chatterjee, Corbae, Nakajima and Ríos-Rull (2007) — priced consumer debt #
###########################################################################

# A household with persistent income risk and occasional large expenses
# borrows unsecured through one-period discount loans `a' < 0` at a price
# `q(a', y)` that reflects its own default risk, and each period in good
# standing chooses whether to file for bankruptcy. Filing erases the debt and starts a spell of exclusion from
# borrowing (saving stays allowed), with an income loss while excluded, ended
# each period with probability `ψ`. Competitive lenders break even loan by
# loan:
#
#     q(a', y) = (1 − Σ_{y', e'} P[y, y'] π(e') d(a', y', e')) / (1 + r)   for a' < 0,
#     q(a', y) = 1 / (1 + r)                                                for a' ≥ 0,
#
# with `d(a, y, e)` the filing decision and `π` the iid expense distribution. `q` is the caller's fixed point
# (`steady_state.jl`); the household block below composes exported stages.
#
#     Expense ∘ Filing ∘ DebtReset ∘ Receipt ∘ Savings ∘ Discount
#             ∘ Readmission ∘ IncomeShock ∘ ExpenseShock
#
# The period opens with the expense and then the filing choice, so a
# household entering with `a` and expense `e` files at `a − e`: `d(a, y, e)` is
# the filing stage's `filing_choice` policy at the grid nodes the expense moves
# it to, weighted as the forward step splits it there.

using HouseholdStages
using LinearAlgebra: dot


# Parameters #
#------------#

@kwdef struct CCNRRParams
    β  :: Float64 = 0.93                 # impatience (β(1+r) < 1) drives borrowing
    σ  :: Float64 = 2.0                  # CRRA
    r  :: Float64 = 0.04                 # lenders' risk-free rate
    λ  :: Float64 = 0.10                 # income lost each period while excluded
    χ  :: Float64 = 0.001                # flat per-period utility cost of a bankruptcy flag
    ψ  :: Float64 = 0.10                 # flag removal probability (mean exclusion 10 years)
    e_grid :: Vector{Float64} = [0.0, 0.45]  # expense shock levels (share of mean income)
    π_e    :: Vector{Float64} = [0.98, 0.02] # iid expense probabilities

    ρ_y :: Float64 = 0.90                # log-income persistence
    σ_y :: Float64 = 0.30                # log-income unconditional std
    N_y :: Int     = 5

    N_a   :: Int     = 120
    a_min :: Float64 = -1.4              # deepest loan on the grid (beyond the debt lenders fund)
    a_max :: Float64 = 6.0
end

Base.Broadcast.broadcastable(p::CCNRRParams) = Ref(p)

const ccnrr_params = CCNRRParams()


# Income process and asset grid (plain data) #
#--------------------------------------------#

"Rouwenhorst `(y_grid, P)` for a log-AR(1), levels normalised to a stationary mean of 1; `P[from, to]`."
function rouwenhorst(N::Int, ρ::Real, σ::Real)
    p = (1 + ρ) / 2
    Θ = [p (1 - p); (1 - p) p]
    for n in 3:N
        Z = zeros(n - 1)
        Θ = p * [Θ Z; Z' 0] + (1 - p) * [Z Θ; 0 Z'] + (1 - p) * [Z' 0; Θ Z] + p * [0 Z'; Z Θ]
        Θ[2:end-1, :] ./= 2
    end
    y = exp.(collect(range(-σ * sqrt(N - 1), σ * sqrt(N - 1); length = N)))
    π = stationary_distribution(Θ)
    return y ./ dot(π, y), Θ
end

"The stationary distribution of a row-stochastic `P` by power iteration."
function stationary_distribution(P::AbstractMatrix; tol = 1e-12, maxiter = 10_000)
    π = fill(1 / size(P, 1), size(P, 1))
    for _ in 1:maxiter
        π_new = P' * π
        maximum(abs.(π_new .- π)) < tol && return π_new
        π = π_new
    end
    return π
end

"Asset grid dense over debt `[a_min, 0]`, coarse over saving; returns `(grid, idx0)` with `grid[idx0] == 0`."
function asset_grid(p::CCNRRParams)
    n_neg = round(Int, 0.5 * p.N_a)
    neg   = collect(range(p.a_min, 0.0; length = n_neg))
    pos   = collect(range(0.0, p.a_max; length = p.N_a - n_neg + 1))[2:end]
    return vcat(neg, pos), n_neg
end


# Savings reward — the loan priced by the borrower's own risk #
#-------------------------------------------------------------#

const INFEASIBLE = -1e10

"""
The `(after, before)` reward matrix for one `(income, status)` stratum: cash on hand `x = g[before]`,
next assets `a' = g[after]`, `c = x − q(a')·a'` with debt priced off `qcol` and saving at `1/(1+r)`.
An excluded household may not borrow (`a' < 0` is ruled out).
"""
function savings_reward(g::Vector{Float64}, qcol, σ::Float64, r::Float64, excluded::Bool)
    M = fill(INFEASIBLE, length(g), length(g))
    for (after, a_next) in enumerate(g)
        a_next < 0 && excluded && continue
        price = a_next < 0 ? qcol[after] : 1 / (1 + r)
        for (before, x) in enumerate(g)
            c = x - price * a_next
            c > 0 && (M[after, before] = u_crra(c, Val(σ)))
        end
    end
    return M
end


# Household block #
#-----------------#

"""
Build the CCNRR household block
`Expense ∘ Filing ∘ DebtReset ∘ Receipt ∘ Savings ∘ Discount ∘ Readmission ∘ IncomeShock ∘
ExpenseShock` with moments
and the filing stage's `filing_choice` policy (the status each cell chooses) attached; returns the
block with its asset grid and income process.
"""
function ccnrr_household(p = ccnrr_params)
    y_grid, P_y = rouwenhorst(p.N_y, p.ρ_y, p.σ_y)
    g, idx0     = asset_grid(p)

    layout = GriddedLayout(
        :wealth => GriddedContinuous(g),
        :income => Discrete(y_grid),
        :expense => Discrete(p.e_grid),
        :status => Discrete([1, 2]),            # 1 = good standing, 2 = bankruptcy flag
    )

    # Expense: the period's expense shock adds to what the household owes.
    expense = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; expense, wealth) -> wealth - expense)

    # Filing: good standing repays or files (→ 2); a flagged household stays flagged.
    stay_flagged(; before, after) = before == 1 ? true : after == 2
    filing = with_moments(DefaultStage(layout; default_penalty = p.χ, avail = stay_flagged);
        filing_choice        = policy((; status_next) -> status_next),
        flagged_after_filing = at_end((; status) -> status == 2 ? 1.0 : 0.0))

    # DebtReset: filing discharges the debt, expense included; a flagged household keeps its
    # savings net of the expense, any excess written off.
    reset = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; status, wealth) -> status == 2 ? max(wealth, 0.0) : wealth)

    # Receipt: loans mature at face value; a flagged household loses a share λ of income.
    receipt = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; status, income, wealth, env) ->
            wealth + (status == 2 ? (1 - env.λ) : 1.0) * income)

    # Savings: choose a' on the grid at the price q(a', y) carried in env.q.
    savings = ArgmaxStage(layout; axis = :wealth,
        reward = (; income, status, env) -> savings_reward(
            g, view(env.q, :, findfirst(==(income), y_grid)), p.σ, env.r, status == 2))
    discount = TimeDiscountingStage(layout; β = p.β)

    # Readmission: the flag is removed with probability ψ; T[to, from].
    readmit = MarkovStage(layout; axis = :status, transition_matrix = [1.0 0.0; p.ψ (1 - p.ψ)]')
    shock   = MarkovStage(layout; axis = :income, transition_matrix = P_y')
    e_shock = MarkovStage(layout; axis = :expense, transition_matrix = repeat(p.π_e', length(p.π_e))')

    hh = expense ∘ filing ∘ reset ∘ receipt ∘ savings ∘ discount ∘ readmit ∘ shock ∘ e_shock
    hh = with_moments(hh;
        mean_assets = at_start(:wealth),
        flagged     = at_start((; status) -> status == 2 ? 1.0 : 0.0),
        in_debt     = at_start((; wealth) -> wealth < 0 ? 1.0 : 0.0),
        mean_debt   = at_start((; wealth) -> max(-wealth, 0.0)))
    return (; hh, grid = g, idx0, y_grid, P_y)
end


"The environment at a price schedule `q` (an `(N_a, N_y)` matrix over `(a', current y)`)."
ccnrr_env(q::AbstractMatrix, p = ccnrr_params) = (; p.r, p.λ, q)

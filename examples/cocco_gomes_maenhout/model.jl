###############################################################
# Cocco–Gomes–Maenhout (2005) — life-cycle portfolio choice     #
###############################################################

# The CGM life-cycle portfolio problem: a finite-horizon household that
# saves AND chooses a risky portfolio share, with non-tradable, hump-shaped
# labor income. The economics: labor income is a bond-like implicit asset
# (human wealth). When young, human wealth dwarfs financial wealth, so the
# optimal share of TOTAL wealth in equities translates into a financial
# portfolio tilted heavily toward stocks (θ near the cap). As financial
# wealth accumulates and human wealth runs down with age, the financial
# share descends toward the Merton interior level. The age-declining risky
# share is the CGM signature.
#
# The household block is the life-cycle Aiyagari chain with a portfolio
# stage APPENDED — and nothing else. It is a `∘`-chain of FOUR existing
# library stages, run along the age-indexed env path by the exported
# `solve_transition_given_env_path!` (`steady_state.jl`):
#
#     IncomeShock ∘ Receipt ∘ ConsumptionSavings ∘ Portfolio
#
#   IncomeShock — `MarkovStage` on the income axis (persistent earnings risk).
#   Receipt     — `WealthChangeStage` `b ↦ b + y(age)·ε` (cash-on-hand). NOTE
#                 there is NO `(1+r)` here (contrast the plain life_cycle
#                 example): the gross return is delivered entirely by the
#                 portfolio stage, so baking it into Receipt too would
#                 double-count it.
#   ConsumptionSavings — `ConsumptionSavingsStage` picks invested wealth `b'`;
#                 `c = x − b'`.
#   Portfolio   — `GaussianLoadingStage`, here read as the portfolio stage
#                 (anchor = R_f, increment = the Gaussian excess return): picks
#                 the CONTINUOUS risky share
#                 `θ ∈ [0, 1]`, so start-of-next-period wealth is
#                 `b'·(R_f + θ·(μ_x + σ_x·Z))` for a truncated-Gaussian excess
#                 return moment-matched to `(R_risky, p_risky)`. The risk-free
#                 leg `R_f` plays the role of the life_cycle `(1+r)`.
#
# **No bespoke household stage is rolled here** — this is exactly the
# `examples/portfolio` chain, run along the age-indexed env path by the exported
# `solve_transition_given_env_path!` in `steady_state.jl`.
#
# The finite-horizon solve is `solve_transition_given_env_path!` with the
# age-earnings hump `y(age)` riding in `env`: one backward sweep from the zero
# terminal continuation, then one forward sweep carrying the newborn cohort.
# Returns and the age-earnings profile are exogenous (partial equilibrium).

using HouseholdStages


# Parameters #
#------------#

@kwdef struct CGMParams
    β :: Float64       = 0.96
    σ :: Float64       = 4.0                        # CRRA; with the premium below, the Merton
                                                    # interior share is ≈ 0.28, well under the cap,
                                                    # so the share has room to descend in old age
                                                    # as financial wealth overtakes human wealth.
    N :: Int           = 25                         # life-cycle periods (ages)
    # Persistent income state (CGM-style 3-state Markov on earnings). A tight
    # spread keeps labor income bond-like (the CGM human-wealth hedge).
    ε_grid :: Vector{Float64} = [0.85, 1.0, 1.15]
    P_ε    :: Matrix{Float64} = [0.80 0.15 0.05;
                                 0.10 0.80 0.10;
                                 0.05 0.15 0.80]
    # Hump-shaped deterministic age earnings (Gourinchas–Parker): a downward
    # quadratic in age peaking at `peak_age`, with a flat retirement
    # replacement after `retire_age`.
    peak_age   :: Int     = 15
    retire_age :: Int     = 20
    y_peak     :: Float64 = 1.0
    y_curv     :: Float64 = 0.5
    repl       :: Float64 = 0.4                     # retirement replacement of peak earnings
    # Portfolio block (mean premium ≈ 5%, excess-return sd ≈ 0.21). The
    # literature's lognormal equity return enters through its first two excess
    # moments — the stage's truncated-Gaussian excess is moment-matched to
    # (R_risky, p_risky) at construction.
    R_f     :: Float64 = 1.02                        # gross risk-free return (the implicit "1+r")
    R_risky :: Vector{Float64} = [0.86, 1.28]        # gross risky returns (mean 1.07)
    p_risky :: Vector{Float64} = [0.5, 0.5]
    share_bounds :: Tuple{Float64, Float64} = (0.0, 1.0)   # continuous risky-share interval (cap = no leverage)
    N_w   :: Int       = 100
    w_min :: Float64   = 0.0
    w_max :: Float64   = 60.0
    # Newborns enter working life with a financial endowment (≈ 1.5× peak
    # earnings) rather than literally zero wealth. This is both realistic and
    # necessary for the CGM share profile: at (or near) zero financial wealth
    # the CRRA continuation value is so concave that the cash-poor young
    # de-risk, whereas the CGM story is that the young hold ~100% equity because
    # their large (bond-like) human wealth substitutes for the riskless asset.
    # The package's `GaussianLoadingStage` allocates over FINANCIAL wealth and does
    # not augment human capital into the portfolio-relevant wealth, so the
    # endowment keeps newborns above the concavity floor through the early ages
    # and recovers the high-young, declining-with-age share. Fully reproducing
    # CGM's flat-high young share without any endowment would need a bespoke
    # human-wealth-augmented portfolio stage — which the dogfooding rule forbids.
    w0_init :: Float64 = 1.5
end

Base.Broadcast.broadcastable(p::CGMParams) = Ref(p)

const cgm_params = CGMParams()


# Earnings profile and the ergodic newborn income distribution #
#-------------------------------------------------------------#

"""
Deterministic age-earnings `y(age)` (Gourinchas–Parker hump): a downward
quadratic in age peaking at `p.peak_age`, normalised to `p.y_peak` at the
peak and dropping toward `p.y_peak·(1−p.y_curv)` at the life endpoints; after
`p.retire_age` earnings are the flat retirement replacement `p.repl·p.y_peak`.
"""
function age_earnings(age::Integer, p = cgm_params)
    age > p.retire_age && return p.repl * p.y_peak
    span = max(p.peak_age - 1, p.N - p.peak_age)        # half-width to the farther endpoint
    drop = p.y_curv * ((age - p.peak_age) / span)^2
    return p.y_peak * (1 - drop)
end

"""
Stationary distribution of the income Markov chain `p.P_ε` — the newborn draw
over the persistent income state. Power-iterates the row-stochastic transpose.
"""
function income_stationary(p = cgm_params)
    n = length(p.ε_grid)
    π = fill(1 / n, n)
    for _ in 1:10_000
        π_next = p.P_ε' * π
        maximum(abs, π_next - π) < 1e-14 && (π = π_next; break)
        π = π_next
    end
    return π ./ sum(π)
end


# Household chain assembly #
#--------------------------#

"""
The CGM life-cycle portfolio block: `IncomeShock ∘ Receipt ∘ ConsumptionSavings ∘
Portfolio`, one within-period chain with `mean_wealth` for the cohort entering
it, `mean_consumption` on the savings leaf and `mean_risky_share` on the
portfolio leaf. `steady_state.jl` runs the chain along the age-indexed env path
with `solve_transition_given_env_path!`, which carries the age-earnings hump
`y(age)` in `env` and pairs each age's moments with the cohort entering it.
"""
function cgm_household(p = cgm_params)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(p.w_min, p.w_max, p.N_w; spacing = :log),
        :income => Discrete(p.ε_grid),
    )

    shock   = MarkovStage(layout; axis = :income, transition_matrix = p.P_ε')
    receipt = WealthChangeStage(layout;                                       # cash-on-hand x = b + y(age)·ε
        wealth_post = (; wealth, income, env) -> wealth + env.y * income)        # NO (1+r): the portfolio stage carries the return
    savings = with_moments(ConsumptionSavingsStage(layout;
            β       = p.β,
            utility = (; c) -> u_crra(c, Val(p.σ)));
        mean_consumption = at_start(consumption()))
    # Gaussian excess-return moments matched to the two-point lottery's excess returns.
    μx = sum(p.p_risky .* (p.R_risky .- p.R_f))                               # 0.05
    σx = sqrt(sum(p.p_risky .* (p.R_risky .- p.R_f) .^ 2) - μx^2)             # 0.21
    portfolio = with_moments(GaussianLoadingStage(layout;                        # next wealth b'·(R_f + θ·(μ_x + σ_x·Z))
            anchor = p.R_f, increment_mean = μx, increment_sd = σx, loading_bounds = p.share_bounds);
        mean_risky_share = at_start((; cell) -> cell.θstar))

    return with_moments(shock ∘ receipt ∘ savings ∘ portfolio;
                        mean_wealth = at_start(:wealth))
end

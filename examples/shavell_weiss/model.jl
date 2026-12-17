#####################################################################
# Shavell and Weiss (1979) — unemployment benefits over the spell   #
#####################################################################

# A risk-averse worker who neither borrows nor saves, as in Shavell and Weiss (1979).
# An unemployed worker chooses how hard to search; the benefit it draws depends on how
# long it has been unemployed. The within-period problem, in time order:
#
#     SearchAndMatch ∘ Income ∘ SpellClock ∘ Discount
#
#   SearchAndMatch — `SearchMatchingStage` on `:emp`: the employed separate at rate δ, then
#                    the unemployed choose a job-finding probability at a convex utility
#                    cost (the search effort).
#   Income         — `UtilityStage`: u(w) when employed, u(b[spell]) when unemployed; the
#                    benefit schedule `b` is read from `env`, so the caller can try paths.
#   SpellClock     — `MarkovStage` on `:spell`: an employed worker's clock resets to 1, an
#                    unemployed worker's clock advances one period (the last level absorbs).
#   Discount       — `TimeDiscountingStage(β)`.
#
# The benefit path that best trades insurance against search incentives is the caller's:
# `steady_state.jl` compares a flat path with declining ones at equal benefit spending.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct ShavellWeissParams
    β   :: Float64 = 0.96          # discount factor
    σ   :: Float64 = 2.0           # CRRA curvature (consumption = income: no saving)
    w   :: Float64 = 1.0           # wage
    δ   :: Float64 = 0.05          # separation rate
    χ       :: Float64 = 6.0       # search-effort cost scale
    A_match :: Float64 = 0.5       # matching efficiency
    θ       :: Float64 = 1.0       # market tightness (fixed)
    N_spell :: Int     = 12        # spell clock; the last level is "N_spell periods or more"
    b_flat  :: Float64 = 0.5       # level of the flat benefit path
end

Base.Broadcast.broadcastable(p::ShavellWeissParams) = Ref(p)

const shavell_weiss_params = ShavellWeissParams()


# Benefit paths and the spell clock (plain data) #
#------------------------------------------------#

"""
The benefit path `b[d] = level · exp(−decline · (d − 1))` over spell lengths `d = 1:N_spell`;
`decline = 0` is the flat path.
"""
benefit_path(level, decline, p = shavell_weiss_params) =
    [level * exp(-decline * (d - 1)) for d in 1:p.N_spell]

"""
The spell-clock transitions `[to, from]` on `N` levels: `reset` sends every level to 1 (a worker
in a job), `advance` moves level `d` to `min(d + 1, N)` (a worker still unemployed).
"""
function spell_clock(N)
    reset   = zeros(N, N); reset[1, :] .= 1.0
    advance = zeros(N, N)
    for d in 1:N
        advance[min(d + 1, N), d] = 1.0
    end
    return (; reset, advance)
end


# Household chain assembly #
#--------------------------#

"""
Build the Shavell–Weiss worker block `SearchAndMatch ∘ Income ∘ SpellClock ∘ Discount` over
`(spell, emp)`, with the unemployment rate, mean spell length among the unemployed and benefit
spending attached as moments. `env` carries the benefit path `b` and tightness `θ`.
"""
function shavell_weiss_household(p = shavell_weiss_params)
    layout = GriddedLayout(
        :spell => Discrete(collect(1:p.N_spell)),
        :emp   => Discrete([:unemp, :emp]),        # 1 = unemployed, 2 = employed
    )

    search_and_match = with_moments(
        SearchMatchingStage(layout;
            separation          = p.δ,
            effort_cost_scale   = p.χ,
            matching_efficiency = p.A_match,
        );
        # p* is the matching weight: the unemployed mass a spell cell loses at the mix over
        # the mass separation delivers to it, both read as by-spell mass moments.
        unemp_pre  = at_start((; emp) -> emp == :unemp ? 1.0 : 0.0; by = :spell),
        emp_pre    = at_start((; emp) -> emp == :emp ? 1.0 : 0.0; by = :spell),
        unemp_post = at_end((; emp) -> emp == :unemp ? 1.0 : 0.0; by = :spell),
    )
    # The moments sit on `Income`, where the period's benefit is paid: after matching,
    # before the clock moves.
    income = moments_at_end(
        UtilityStage(layout;
            utility = (; spell, emp, env) -> u_crra(emp == :emp ? p.w : env.b[spell], Val(p.σ)),
        );
        unemployment = (; emp) -> emp == :unemp ? 1.0 : 0.0,
        spell_sum    = (; spell, emp) -> emp == :unemp ? Float64(spell) : 0.0,
        spending     = (; spell, emp, env) -> emp == :unemp ? env.b[spell] : 0.0,
    )
    clock = spell_clock(p.N_spell)
    spell_clock_stage = MarkovStage(layout; axis = :spell,
        transition_matrix = (; emp) -> emp == :emp ? clock.reset : clock.advance,
    )
    discount = TimeDiscountingStage(layout; β = p.β)

    return search_and_match ∘ income ∘ spell_clock_stage ∘ discount
end


# Env builder (plain function) #
#------------------------------#

"The env consumed by the chain: a benefit path and the (fixed) tightness."
shavell_weiss_env(b, p = shavell_weiss_params) = (; b, θ = p.θ)

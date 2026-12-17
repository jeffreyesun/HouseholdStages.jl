####################################################################
# Longevity effort (Grossman survival / Pijoan-Mas–Ríos-Rull 2014)  #
####################################################################

# A life-cycle household that pays a CONVEX EFFORT COST to RAISE its own
# per-period survival probability — the "value of life" / health-effort margin
# of Grossman (1972) and Pijoan-Mas & Ríos-Rull (2014). The whole point of this
# Part-3 example: survival itself is the retention choice, and the household
# block is FIVE existing library stages, in time order, with **no bespoke
# household stage rolled here** —
#
#     Survival ∘ Receipt ∘ ConsumptionSavings ∘ AdvanceAgeStage ∘ EntryStage
#
# `Survival`  — `RetentionStage` on the `:alive` axis. `K_A = I` (stay on the
#               current alive/dead state) and `K_B = death_kernel` is CERTAIN
#               death (alive → dead w.p. 1, dead → dead absorbing). The blended
#               alive row is `θ·[1,0] + (1−θ)·[0,1] = [θ, 1−θ]`, so the chosen
#               survival probability IS `θ`, bought at convex effort cost
#               `c(θ) = θ²/(2κ)` (in UTILS). The closed form is
#               `V = (death value) + c*(alive value − death value)` — survival
#               effort rises with the continuation value of being alive (the
#               value-of-life mechanism). This is the same `MixingStage` machinery
#               as `examples/insurance`, but the retention axis is `:alive`
#               (survival) rather than `:wealth` (the asset stock), and distinct
#               from `examples/health` where survival is a CapitalInvestment +
#               health-dependent Markov rather than a direct retention choice.
# `Receipt`   — `WealthChangeStage` `a ↦ (1+r)·a + y`: return on assets plus
#               labour income (cash-on-hand).
# `ConsumptionSavings` — `ConsumptionSavingsStage` picks next-period wealth on
#               the grid; `c = x − a'`, CRRA flow plus a per-period flow value of
#               being alive `b̄` (the value-of-life normalization — see below).
#               The dead earn ZERO flow, so the dead-state value stays pinned at
#               0 and `alive value − death value = V_alive > 0` drives `θ`.
#
# IMPORTANT FIDELITY CAVEAT. `RetentionStage`'s effort cost `c(θ)` is a UTILS
# (effort-disutility) cost, entering `V` additively through the Fenchel conjugate
# — it is NOT a resource cost competing with consumption out of the budget. So
# wealth affects survival ONLY through the continuation value of being alive
# (richer ⇒ higher `V_alive` ⇒ more survival effort), not through a medical-
# spending budget drain. The resource-cost version (medical expenditure paid out
# of cash-on-hand) is NOT expressible by `RetentionStage`; it needs an investment
# block on a health/survival stock (cf. `examples/health`).
# This example is the utils-cost reading honestly, and the
# "pay convex cost not to transition (on the alive axis)" reading.
#
# Age as a state. Mortality leaks mass to the absorbing dead
# state, so a stationary distribution needs a birth source: `EntryStage` injects
# a newborn cohort alive at `w0` every period and `AdvanceAgeStage` ages every
# household, the oldest leaving the population. The block's stationary `Λ` is
# then the life-cycle cross-section — one cohort at each age, decaying along its
# chosen survival curve, with total mass conserved (it accumulates in `dead`)
# until it leaves at the top — and the stationary solve gives both the
# finite-horizon `V` (death at the top ends the recursion) and that cross-section.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct LongevityParams
    β          :: Float64 = 0.96       # patience
    σ          :: Float64 = 2.0        # CRRA
    r          :: Float64 = 0.03       # exogenous net return on wealth
    y          :: Float64 = 1.0        # labour income while alive
    flow_alive :: Float64 = 11.0       # per-period flow VALUE OF BEING ALIVE (value-of-life normalization)
    cost_curvature :: Float64 = 0.05   # κ in the effort cost c(θ)=θ²/(2κ) (UTILS); larger ⇒ cheaper survival
    N_age      :: Int     = 40         # life-cycle length (ages)
    w0         :: Float64 = 5.0        # wealth at birth (cohort starts here, alive)
    N_w        :: Int     = 80         # wealth grid points
    w_min      :: Float64 = 0.0
    w_max      :: Float64 = 40.0
end

Base.Broadcast.broadcastable(p::LongevityParams) = Ref(p)

const longevity_params = LongevityParams()


# Death kernel (plain economic data — a row-stochastic :alive transition) #
#-------------------------------------------------------------------------#

"""
The CERTAIN-death kernel `K_B[from, to]` on the 2-state `:alive` axis
`[:alive, :dead]`: an alive agent transitions to dead w.p. 1 (`[0, 1]`) and the
dead state is absorbing (`[0, 1]`). Handed to `RetentionStage` as its `exit_kernel`
(`K_A = I` is supplied by `RetentionStage`); the blended alive row is then
`[θ, 1−θ]`, so the retention weight `θ` IS the survival probability. Plain data,
not a household stage.
"""
death_kernel() = [0.0 1.0;
                  0.0 1.0]


# Household chain assembly — FIVE library stages, NO bespoke stage #
#-----------------------------------------------------------------#

"""
The newborn cohort's start-of-period law at age 1: wealth at the grid point
nearest `w0`, alive, and mass one. Every other age is empty — the newborn enters
through `EntryStage` and is aged by `AdvanceAgeStage`.
"""
function newborn_distribution(p = longevity_params)
    wealth_axis = GriddedContinuous(p.w_min, p.w_max, p.N_w; spacing = :log)
    i0 = argmin(abs.(collect(Float64, axisvalues(wealth_axis)) .- p.w0))
    g = zeros(p.N_w, 2, p.N_age)
    g[i0, 1, 1] = 1.0
    return g
end

"""
Build the longevity-effort household block `Survival ∘ Receipt ∘ ConsumptionSavings
∘ AdvanceAgeStage ∘ EntryStage` over the `(wealth, alive, age)` layout, with
`living_mass = ∫ 1{alive} dΛ` and `wealth_living = ∫ wealth·1{alive} dΛ` attached
to the savings choice's end, and `alive_mass_in = ∫ 1{alive} dΛ` and
`C_alive = ∫ c·1{alive} dΛ` attached to its start, each kept `by = :age`.
`AdvanceAgeStage` ages every household and drops the oldest cohort; `EntryStage`
injects the newborn cohort at age 1. Five existing stages, no bespoke household
stage: survival is a `RetentionStage` on the `:alive` axis (`K_A = I`, `K_B =
certain death`), so the retention weight `θ` is the survival probability bought at
convex utils effort cost. The dead earn zero flow utility (`cell.alive == :dead`),
pinning the death-state value at 0 so `θ` is driven by the value of being alive.
"""
function longevity_household(p = longevity_params)
    wealth_axis = GriddedContinuous(p.w_min, p.w_max, p.N_w; spacing = :log)
    layout = GriddedLayout(
        :wealth => wealth_axis,
        :alive  => Discrete([:alive, :dead]),
        :age    => Discrete(collect(1:p.N_age)),
    )

    survival = RetentionStage(layout; axis = :alive,
        exit_kernel    = death_kernel()',                 # K_B: certain death; K_A = I (survive) built in
        cost_scale     = inv(p.cost_curvature))
    survival = with_moments(survival; θ = policy((; cell) -> cell.θstar))
    receipt = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, env) -> (1 + env.r) * wealth + env.y)
    savings = with_moments(ConsumptionSavingsStage(layout;
            β       = p.β,
            utility = (; c, alive) -> alive == :dead ? 0.0 :
                                      p.flow_alive + u_crra(c, Val(p.σ)));   # utility reads :alive beyond the operative :wealth axis
        C_alive       = at_start((; alive, wealth, cell) -> alive == :alive ? wealth - cell.destinations : 0.0, by = :age),
        alive_mass_in = at_start((; alive) -> alive == :alive ? 1.0 : 0.0, by = :age),
        living_mass   = at_end((; alive) -> alive == :alive ? 1.0 : 0.0, by = :age),
        wealth_living = at_end((; alive, wealth) -> alive == :alive ? wealth : 0.0, by = :age))

    aging = AdvanceAgeStage(layout; absorb_top = false)
    entry = EntryStage(layout; entry = newborn_distribution(p))

    return survival ∘ receipt ∘ savings ∘ aging ∘ entry
end


# Exogenous prices (plain function, partial equilibrium) #
#--------------------------------------------------------#

"The exogenous env for the longevity household: net return `r` and labour income `y`."
longevity_env(p = longevity_params) = (; r = p.r, y = p.y)

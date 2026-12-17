##################################################################
# French (2005) — retirement, saving, health and survival risk    #
##################################################################

# Older workers aged 51 … 90 choose each year whether to work and how much to
# save. Health is good or bad and persistent; bad health lowers the wage, raises
# the disutility of work and lowers survival. Social Security is claimable from
# 62, half withheld from those still working before 65 (the earnings test), and
# paid in full from 65. Leaving work is final, and work is not possible after
# 70. A consumption floor stands
# in for means-tested transfers. The stationary cross-section of all cohorts is
# the steady state of one household block:
#
#     Health ∘ Participation ∘ Receipt ∘ ConsumptionSavings ∘ Death ∘ Aging ∘ Birth
#
# Health             — `MarkovStage` on `:health`.
# Participation      — `ArgmaxStage` on `:work`, a reward matrix per (health, age):
#                      working costs the disutility d(health, age); returning
#                      to work, or working after `age_max_work`, is ruled out
#                      (−Inf).
# Receipt            — `WealthChangeStage`: (1+r)·a + wage·work + Social Security,
#                      floored at `c_floor`.
# ConsumptionSavings — `ConsumptionSavingsStage`, CRRA in consumption.
# Death              — `ExogenousExit`, survival s(health, age), no bequest.
# Aging              — `AdvanceAgeStage`, the oldest leave.
# Birth              — `EntryStage`, 51-year-olds at `a_init` in the stationary
#                      health distribution, scaled so the population is one.

using HouseholdStages
using LinearAlgebra


# Parameters #
#------------#

@kwdef struct FrenchParams
    β     :: Float64 = 0.98
    σ     :: Float64 = 2.0
    r     :: Float64 = 0.03
    age0  :: Int     = 51                       # age at the first period
    N     :: Int     = 40                       # ages 51 … 90
    P_h   :: Matrix{Float64} = [0.95 0.05;      # health 1 = good, 2 = bad, row-stochastic
                                0.25 0.75]
    wage0 :: Float64 = 1.0                      # wage at 51 in good health
    wage_decline :: Float64 = 0.01              # yearly decline of the wage
    wage_bad     :: Float64 = 0.75              # wage multiplier in bad health
    d0       :: Float64 = 0.40                  # disutility of work at 51, good health
    d_growth :: Float64 = 0.06                  # yearly growth of the disutility
    d_bad    :: Float64 = 1.6                   # disutility multiplier in bad health
    ss_age      :: Int     = 62                 # earliest claiming age
    ss_full_age :: Int     = 65                 # earnings test ends
    age_max_work :: Int    = 70
    ss_benefit  :: Float64 = 0.45
    ss_withheld :: Float64 = 0.5                # share of the benefit the earnings test withholds
    c_floor     :: Float64 = 0.15
    s_good  :: Float64 = 0.997                  # survival at 51
    s_slope :: Float64 = 0.0015                 # yearly decline of survival
    s_bad   :: Float64 = 0.03                   # survival penalty of bad health
    a_init  :: Float64 = 3.0                    # assets at 51
    N_w   :: Int     = 70
    w_max :: Float64 = 25.0
end

Base.Broadcast.broadcastable(p::FrenchParams) = Ref(p)

const french_params = FrenchParams()


# Profiles by health and age #
#----------------------------#

"Calendar age of age index `a`."
calendar_age(a, p=french_params) = p.age0 + a - 1

"Hourly wage by health and age index."
french_wage(health, a, p=french_params) = p.wage0 * (1 - p.wage_decline)^(a - 1) * (health == 2 ? p.wage_bad : 1.0)

"Disutility of a year of work by health and age index."
disutility(health, a, p=french_params) = p.d0 * (1 + p.d_growth)^(a - 1) * (health == 2 ? p.d_bad : 1.0)

"Social Security received from `ss_age`, a share `ss_withheld` held back from workers younger than `ss_full_age`."
function social_security(work, a, p=french_params)
    age = calendar_age(a, p)
    age < p.ss_age && return 0.0
    return (work == 1 && age < p.ss_full_age) ? (1 - p.ss_withheld) * p.ss_benefit : p.ss_benefit
end

"Survival to the next age by health and age index."
survival(health, a, p=french_params) = clamp(p.s_good - p.s_slope * (a - 1) - (health == 2 ? p.s_bad : 0.0), 0.0, 1.0)

"Participation reward `M[work′, work]` at (health, age): the disutility of work; returning to work after leaving, or working past `age_max_work`, is ruled out."
function participation_reward(health, a, p=french_params)
    d = calendar_age(a, p) > p.age_max_work ? -Inf : -disutility(health, a, p)
    return [0.0 0.0; -Inf d]
end

"Stationary distribution of the health chain."
function health_stationary(p=french_params)
    vals, vecs = eigen(collect(p.P_h'))
    π = real.(vecs[:, argmin(abs.(vals .- 1))])
    return π ./ sum(π)
end

"Expected number of periods a newborn lives, by iterating the health chain against survival."
function life_expectancy(p=french_params)
    m, total = health_stationary(p), 0.0
    for a in 1:p.N
        m = p.P_h' * m                               # the period's health draw
        total += sum(m)
        m = m .* survival.(1:2, a, p)
    end
    return total
end


# Household block #
#-----------------#

"""
The French household block `Health ∘ Participation ∘ Receipt ∘ ConsumptionSavings ∘ Death ∘ Aging
∘ Birth` on `(wealth, health, work, exiting, age)`, with participation and population by age and
health, assets by age and the aggregate population attached.
"""
function french_household(p=french_params)
    layout = GriddedLayout(
        :wealth  => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :health  => Discrete([1, 2]),
        :work    => Discrete([0, 1]),
        :exiting => Discrete([0]),
        :age     => Discrete(collect(1:p.N)),
    )
    newborns = zeros(layout_size(layout))
    i_init = argmin(abs.(axis_grid(layout, :wealth) .- p.a_init))
    newborns[i_init, :, 2, 1, 1] .= health_stationary(p) ./ life_expectancy(p)

    health        = MarkovStage(layout; axis = :health, transition_matrix = p.P_h')
    participation = with_moments(ArgmaxStage(layout; axis = :work, reward = (; health, age) -> participation_reward(health, age, p));
                                 work_by_age = at_end(:work; by = (:age, :health)),
                                 pop_by_age  = at_end(1.0; by = (:age, :health)))
    receipt = WealthChangeStage(layout;
        wealth_post = (; wealth, health, work, age, env) ->
            max((1 + env.r) * wealth + work * french_wage(health, age, p) + social_security(work, age, p), p.c_floor))
    savings = ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)))
    death   = ExogenousExit(layout; survival = (; health, age) -> survival(health, age, p), bequest = 0.0)
    aging   = AdvanceAgeStage(layout; absorb_top = false)
    birth   = EntryStage(layout; entry = newborns)

    hh = health ∘ participation ∘ receipt ∘ savings ∘ death ∘ aging ∘ birth
    return with_moments(hh; pop = at_start(1.0), A_by_age = at_start(:wealth; by = :age))
end

"The exogenous environment: the interest rate."
french_env(p=french_params) = (; p.r)

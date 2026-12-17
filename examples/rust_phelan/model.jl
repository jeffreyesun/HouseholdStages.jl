##################################################################
# Rust–Phelan (1997) — retirement and Social Security claiming    #
##################################################################

# Older workers aged 51 … 90, who cannot save or borrow, choose each year
# whether to keep working or to retire and claim Social Security. Claiming is
# possible from 62 and forced at 70; the benefit is fixed at claiming and grows
# with the claiming age — by 6⅔% a year up to the normal age 65, by only 3% a
# year after it, the actuarially unfair credit of the 1980s rules. Health is good
# or bad; bad health lowers the wage, raises the disutility of work and lowers
# survival. The `:status` axis is 0 while working and the claiming age once
# retired, so a retiree carries its benefit with it. The stationary
# cross-section of all cohorts is the steady state of one household block:
#
#     Health ∘ Claim ∘ Flow ∘ Death ∘ Discount ∘ Aging ∘ Birth
#
# Health   — `MarkovStage` on `:health`.
# Claim    — `LogitChoiceStage` on `:status`, a cost matrix per age: a worker
#            keeps working or moves to the status of this age's claim, by a
#            logit in the two values (Rust and Phelan's extreme-value taste
#            shocks); a retiree stays where it is.
# Flow     — `UtilityStage`: log of the wage less the disutility of work, or log
#            of the benefit; consumption is income.
# Death    — `ExogenousExit`, survival s(health, age), no bequest.
# Discount — `TimeDiscountingStage`.
# Aging    — `AdvanceAgeStage`, the oldest leave.
# Birth    — `EntryStage`, 51-year-old workers in the stationary health
#            distribution, scaled so the population is one.

using HouseholdStages
using LinearAlgebra


# Parameters #
#------------#

@kwdef struct RPParams
    β     :: Float64 = 0.96
    age0  :: Int     = 51
    N     :: Int     = 40                       # ages 51 … 90
    P_h   :: Matrix{Float64} = [0.95 0.05;      # health 1 = good, 2 = bad, row-stochastic
                                0.25 0.75]
    wage0        :: Float64 = 1.0
    wage_decline :: Float64 = 0.01
    wage_bad     :: Float64 = 0.75
    d0       :: Float64 = 0.25                  # disutility of work at 51, good health
    d_growth :: Float64 = 0.10
    d_bad    :: Float64 = 1.5
    early_age  :: Int     = 62
    normal_age :: Int     = 65
    late_age   :: Int     = 70
    pia        :: Float64 = 0.55                # benefit claimed at the normal age
    reduction  :: Float64 = 1 / 15              # yearly reduction before the normal age
    credit     :: Float64 = 0.03                # yearly credit after it
    ε          :: Float64 = 0.25                # scale of the extreme-value taste shocks
    s_good  :: Float64 = 0.997
    s_slope :: Float64 = 0.0015
    s_bad   :: Float64 = 0.03
end

Base.Broadcast.broadcastable(p::RPParams) = Ref(p)

const rp_params = RPParams()


# Profiles, benefits and the claiming menu #
#------------------------------------------#

"Calendar age of age index `a`."
calendar_age(a, p=rp_params) = p.age0 + a - 1

"Levels of `:status`: 0 while working, then each claiming age."
status_levels(p=rp_params) = [0; p.early_age:p.late_age]

rp_wage(health, a, p=rp_params) = p.wage0 * (1 - p.wage_decline)^(a - 1) * (health == 2 ? p.wage_bad : 1.0)
disutility(health, a, p=rp_params) = p.d0 * (1 + p.d_growth)^(a - 1) * (health == 2 ? p.d_bad : 1.0)
survival(health, a, p=rp_params) = clamp(p.s_good - p.s_slope * (a - 1) - (health == 2 ? p.s_bad : 0.0), 0.0, 1.0)

"Benefit for life when claimed at calendar age `A`."
benefit(A, p=rp_params) = A < p.normal_age ? p.pia * (1 - p.reduction * (p.normal_age - A)) : p.pia * (1 + p.credit * (A - p.normal_age))

"Flow utility at (status, health, age): consumption is income."
flow(status, health, a, p=rp_params) =
    status == 0 ? log(rp_wage(health, a, p)) - disutility(health, a, p) : log(benefit(status, p))

"""
The claiming cost `C[status′, status]` at age index `a`: a worker may keep working (until the
late age) or claim at this age, at the late age's terms from then on; a retiree keeps its status;
every other move costs `Inf`.
"""
function claim_cost(a, p=rp_params)
    levels, age = status_levels(p), calendar_age(a, p)
    C = fill(Inf, length(levels), length(levels))
    age < p.late_age && (C[1, 1] = 0.0)
    age >= p.early_age && (C[findfirst(==(min(age, p.late_age)), levels), 1] = 0.0)
    for j in 2:length(levels)
        C[j, j] = 0.0
    end
    return C
end

"Stationary distribution of the health chain."
function health_stationary(p=rp_params)
    vals, vecs = eigen(collect(p.P_h'))
    π = real.(vecs[:, argmin(abs.(vals .- 1))])
    return π ./ sum(π)
end

"Expected number of periods a newborn lives, by iterating the health chain against survival."
function life_expectancy(p=rp_params)
    m, total = health_stationary(p), 0.0
    for a in 1:p.N
        m = p.P_h' * m
        total += sum(m)
        m = m .* survival.(1:2, a, p)
    end
    return total
end


# Household block #
#-----------------#

"""
The Rust–Phelan household block `Health ∘ Claim ∘ Flow ∘ Death ∘ Discount ∘ Aging ∘ Birth` on
`(health, status, exiting, age)`, with the population by age and status attached after the claim.
"""
function rp_household(p=rp_params)
    layout = GriddedLayout(
        :health  => Discrete([1, 2]),
        :status  => Discrete(status_levels(p)),
        :exiting => Discrete([0]),
        :age     => Discrete(collect(1:p.N)),
    )
    newborns = zeros(layout_size(layout))
    newborns[:, 1, 1, 1] .= health_stationary(p) ./ life_expectancy(p)

    health   = MarkovStage(layout; axis = :health, transition_matrix = p.P_h')
    claim    = with_moments(LogitChoiceStage(layout; axis = :status, cost_matrix = (; age) -> claim_cost(age, p), ε = p.ε);
                            pop_by_status = at_end(1.0; by = (:age, :status)),
                            work_by_health = at_end((; status) -> status == 0 ? 1.0 : 0.0; by = (:age, :health)),
                            pop_by_health  = at_end(1.0; by = (:age, :health)))
    utility  = UtilityStage(layout; utility = (; status, health, age) -> flow(status, health, age, p))
    death    = ExogenousExit(layout; survival = (; health, age) -> survival(health, age, p), bequest = 0.0)
    discount = TimeDiscountingStage(layout; β = p.β)
    aging    = AdvanceAgeStage(layout; absorb_top = false)
    birth    = EntryStage(layout; entry = newborns)

    return health ∘ claim ∘ utility ∘ death ∘ discount ∘ aging ∘ birth
end

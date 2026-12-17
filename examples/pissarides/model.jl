###########################################################################
# Pissarides (1992) — loss of skill during unemployment                    #
###########################################################################

# A risk-neutral worker lives two periods. It enters young, skilled and unemployed;
# each period, if unemployed, it chooses a job-finding probability at a search cost
# that falls with market tightness θ, and a job lasts one period. A worker unemployed
# while young loses its skill, so if still searching when old it is worth less to a
# firm and earns less. Firms create jobs by free entry against the expected value of
# the workers they meet, so a spell of high unemployment leaves a low-skilled pool of
# searchers, fewer jobs and more unemployment the next period. The within-period
# problem, in time order:
#
#     SearchAndMatch ∘ Earn ∘ LoseSkill ∘ Discount ∘ Age ∘ Enter
#
#   SearchAndMatch — `SearchMatchingStage` on `:emp`: every job ends (separation 1),
#                    then the unemployed choose a job-finding probability; θ from `env`.
#                    Carries the moments of who is matched, by skill and age, and the
#                    boundary masses the reported job-finding probability is read from.
#   Earn           — `UtilityStage`: the wage φ·y_skill when employed, b when unemployed.
#   LoseSkill      — `MarkovStage` on `:skill`: a young worker who is unemployed loses
#                    its skill; everyone else keeps theirs.
#   Discount       — `TimeDiscountingStage(β)`.
#   Age            — `AdvanceAgeStage`: the young become old, the old leave.
#   Enter          — `EntryStage`: a cohort of mass 1/2 enters young, skilled, unemployed.
#
# The thin-market feedback on job creation is the caller's: `steady_state.jl` closes
# θ by free entry, κ = q(θ)·J̄, where J̄ is the firm's share of output averaged over the
# workers it is matched with.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct PissaridesParams
    β :: Float64 = 0.9                  # discount factor across the two periods of life
    y :: Vector{Float64} = [1.0, 0.6]   # output of a skilled and an unskilled worker
    φ :: Float64 = 0.5                  # worker's share of output (the wage)
    b :: Float64 = 0.2                  # value of a period of unemployment
    χ       :: Float64 = 0.15           # search-effort cost scale
    A_match :: Float64 = 0.5            # matching efficiency
    η       :: Float64 = 0.5            # elasticity of the vacancy-filling rate q(θ) = A·θ^(−η)
    κ       :: Float64 = 0.25           # cost of a vacancy
end

Base.Broadcast.broadcastable(p::PissaridesParams) = Ref(p)

const pissarides_params = PissaridesParams()


# Plain data and the firm side #
#------------------------------#

"The skill transitions `[to, from]` on `(:high, :low)`: `lose` sends both to `:low`, `keep` is the identity."
skill_transitions() = (; lose = [0.0 0.0; 1.0 1.0], keep = [1.0 0.0; 0.0 1.0])

"Output of a worker of `skill`."
output(skill, p = pissarides_params) = skill == :high ? p.y[1] : p.y[2]

"""
The tightness at which free entry holds, `κ = q(θ)·J̄` with `q(θ) = A·θ^(−η)`, given the firm's
expected value `J̄` of a filled job: `θ = (A·J̄/κ)^(1/η)`.
"""
free_entry_tightness(J̄, p = pissarides_params) = (p.A_match * J̄ / p.κ)^(1 / p.η)

"The firm's expected value of a filled job, `(1 − φ)·y` averaged over the matches by skill."
expected_job_value(m, p = pissarides_params) =
    (1 - p.φ) * (m.matched_high * p.y[1] + m.matched_low * p.y[2]) / (m.matched_high + m.matched_low)


# Household chain assembly #
#--------------------------#

"""
Build the Pissarides worker block `SearchAndMatch ∘ Earn ∘ LoseSkill ∘ Discount ∘ Age ∘ Enter`
over `(skill, emp, age)`, with matches by skill and unemployment by age attached after matching,
and the boundary masses the job-finding probability `p*` is read from.
"""
function pissarides_household(p = pissarides_params)
    layout = GriddedLayout(
        :skill => Discrete([:high, :low]),
        :emp   => Discrete([:unemp, :emp]),          # 1 = unemployed, 2 = employed
        :age   => Discrete([1, 2]),                  # 1 = young, 2 = old
    )
    S = skill_transitions()

    is(f) = (; skill, emp, age) -> f(skill, emp, age) ? 1.0 : 0.0
    search_and_match = with_moments(
        SearchMatchingStage(layout;
            separation          = 1.0,               # a job lasts one period
            effort_cost_scale   = p.χ,
            matching_efficiency = p.A_match,
        );
        matched_high = at_end(is((s, e, a) -> e == :emp && s == :high)),
        matched_low  = at_end(is((s, e, a) -> e == :emp && s == :low)),
        unemp_young  = at_end(is((s, e, a) -> e == :unemp && a == 1)),
        unemp_old    = at_end(is((s, e, a) -> e == :unemp && a == 2)),
        low_old      = at_end(is((s, e, a) -> s == :low && a == 2)),
        # p* is the matching weight: every job ends (separation 1), so the employed mass
        # the mix produces over the total mass reaching it is p*. Both sides are by-cell
        # mass moments.
        unemp_pre  = at_start((; emp) -> emp == :unemp ? 1.0 : 0.0; by = (:skill, :age)),
        emp_pre    = at_start((; emp) -> emp == :emp ? 1.0 : 0.0; by = (:skill, :age)),
        emp_post   = at_end((; emp) -> emp == :emp ? 1.0 : 0.0; by = (:skill, :age)),
    )
    earn = UtilityStage(layout;
        utility = (; skill, emp) -> emp == :emp ? p.φ * output(skill, p) : p.b,
    )
    lose_skill = MarkovStage(layout; axis = :skill,
        transition_matrix = (; emp, age) -> emp == :unemp && age == 1 ? S.lose : S.keep)
    discount = TimeDiscountingStage(layout; β = p.β)
    age      = AdvanceAgeStage(layout; absorb_top = false)
    enter    = EntryStage(layout;
        entry = (; skill, emp, age) -> skill == :high && emp == :unemp && age == 1 ? 0.5 : 0.0,
    )

    return search_and_match ∘ earn ∘ lose_skill ∘ discount ∘ age ∘ enter
end


# Env builder (plain function) #
#------------------------------#

"The env consumed by the chain: market tightness."
pissarides_env(θ) = (; θ)

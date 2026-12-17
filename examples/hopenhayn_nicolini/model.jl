###########################################################################
# Hopenhayn and Nicolini (1997), "Optimal Unemployment Insurance"         #
###########################################################################

# A risk-averse worker who cannot save or borrow is unemployed. Each week it consumes what the
# insurance agency gives it and chooses a search effort a ≥ 0 the agency cannot see; with
# probability p(a) = 1 − exp(−r·a) it finds a permanent job at wage w from the next week on.
# Period utility is u(c) − a with u(c) = c^(1−σ)/(1−σ). The agency's contract pays a benefit
# b_d in the d-th week of a spell and, once the worker is employed, levies a permanent tax τ_d
# that depends on the week d in which the job was found. Facing that contract the worker solves
#
#     U_d = u(b_d) − a + β·[ p(a)·E_d + (1 − p(a))·U_{d+1} ],    E_d = u(w − τ_d)/(1 − β),
#
# with first-order condition β·p′(a)·(E_d − U_{d+1}) = 1 at an interior a. The block chooses
# the job-finding probability p directly, at the effort p⁻¹(p) = −log(1 − p)/r it requires, so
# the condition reads p = 1 − 1/(r·β·(E_d − U_{d+1})). The within-period problem, in time order:
#
#     Turnover ∘ Arrive ∘ Consume ∘ Search ∘ Clock ∘ Discount
#
#   Turnover — `PointwiseScaleStage`: a share 1 − β of every cell leaves the population; V is
#              left alone, so the worker's problem is untouched.
#   Arrive   — `EntryStage`: the same mass 1 − β arrives in week 1 of a spell, so the
#              population stays at one and its cross-section is a cohort's path weighted by β^t.
#   Consume  — `UtilityStage`: u(b[spell]) when unemployed, u(w − τ[spell]) when employed; the
#              contract (b, τ) is read from `env`, so the caller can try any.
#   Search   — `MixingStage` on `:status`: the unemployed choose p, a lottery between a job
#              (`K_A`) and another week of search (`K_B`), at cost −log(1 − p)/r; the employed
#              rows of the two kernels coincide, so their choice is degenerate (p* = 0).
#   Clock    — `MarkovStage` on `:spell`: an unemployed worker's week advances (the last level
#              absorbs); an employed worker keeps the week its job was found in, which fixes its tax.
#   Discount — `TimeDiscountingStage(β)`.
#
# The block is the worker's problem. The paper's subject, the agency's choice of the contract
# by the recursion in promised utility, is the caller's: `steady_state.jl` solves it and feeds
# its contract to this block.

using HouseholdStages
using LinearAlgebra


# Parameters #
#------------#

@kwdef struct HopenhaynNicoliniParams
    β       :: Float64 = 0.999      # weekly discount factor
    σ       :: Float64 = 0.5        # curvature of u(c) = c^(1−σ)/(1−σ)
    w       :: Float64 = 100.0      # wage
    p_aut   :: Float64 = 0.1        # weekly job-finding probability in autarky; calibrates r
    N_spell :: Int     = 104        # weeks of the spell clock; the last level is "104 or more"

    # The benchmark system: a constant replacement ratio for a fixed number of weeks.
    replacement :: Float64 = 0.5
    weeks       :: Int     = 26

    # The agency's grid in promised utility, around the autarky value.
    N_V     :: Int     = 150
    V_below :: Float64 = 4000.0
    V_above :: Float64 = 1000.0
end

Base.Broadcast.broadcastable(p::HopenhaynNicoliniParams) = Ref(p)

const hopenhayn_nicolini_params = HopenhaynNicoliniParams()


# Preferences and the search technology #
#---------------------------------------#

"Period utility of consumption `u(c) = c^(1−σ)/(1−σ)`, finite at `c = 0`."
felicity(c, p = hopenhayn_nicolini_params) = max(c, zero(c))^(1 - p.σ) / (1 - p.σ)

"The consumption `u⁻¹(x)` that delivers utility `x`."
felicity_inverse(x, p = hopenhayn_nicolini_params) = (max(x, zero(x)) * (1 - p.σ))^(1 / (1 - p.σ))

"The value `u(w)/(1 − β)` of a job at the untaxed wage."
untaxed_job_value(p = hopenhayn_nicolini_params) = felicity(p.w, p) / (1 - p.β)

"""
The search efficiency `r` and the autarky value `V_aut` at which a worker with no benefit finds
a job with probability `p_aut`. With `D = u(w)/(1 − β) − V_aut`, the Bellman equation
`V_aut = −a + β·[p·u(w)/(1 − β) + (1 − p)·V_aut]` and the first-order condition
`β·r·(1 − p)·D = 1` solve in closed form.
"""
function autarky(p = hopenhayn_nicolini_params)
    q = 1 - p.p_aut
    D = felicity(p.w, p) / (1 - p.β * q + p.β * q * log(q))
    r = 1 / (p.β * q * D)
    return (; r, V_aut = untaxed_job_value(p) - D, a_aut = -log(q) / r)
end

"The effort `−log(1 − p)/r` a job-finding probability `p` requires."
effort(prob, r) = -log1p(-prob) / r


# Household chain assembly #
#--------------------------#

"""
The spell clock `[to, from]` on `N` weeks: `advance` moves week `d` to `min(d + 1, N)`.
"""
spell_advance(N) = [Float64(i == min(j + 1, N)) for i in 1:N, j in 1:N]

"""
Build the Hopenhayn–Nicolini worker block `Turnover ∘ Arrive ∘ Consume ∘ Search ∘ Clock ∘ Discount`
over `(spell, status)`, with the unemployment rate and the agency's net spending attached on
`Consume` and the job-finding probability `p*` tabulated on `Search`. `env` carries the
contract: benefits `b` and taxes `τ`, each indexed by the week of the spell.
"""
function hopenhayn_nicolini_household(p = hopenhayn_nicolini_params)
    layout = GriddedLayout(
        :spell  => Discrete(collect(1:p.N_spell)),
        :status => Discrete([:unemp, :emp]),          # 1 = unemployed, 2 = employed
    )
    (; r) = autarky(p)
    advance, stay = spell_advance(p.N_spell), Matrix(1.0I, p.N_spell, p.N_spell)

    turnover = PointwiseScaleStage(layout; backward = 1.0, forward = p.β)
    arrive   = EntryStage(layout;
        entry = (; spell, status) -> spell == 1 && status == :unemp ? 1 - p.β : 0.0)
    consume  = moments_at_end(
        UtilityStage(layout;
            utility = (; spell, status, env) ->
                felicity(status == :unemp ? env.b[spell] : p.w - env.τ[spell], p));
        unemployment = (; status) -> status == :unemp ? 1.0 : 0.0,
        spending     = (; spell, status, env) -> status == :unemp ? env.b[spell] : -env.τ[spell],
    )
    search = with_moments(
        MixingStage(layout; axis = :status,
            K_A = [0.0 0.0; 1.0 1.0],                 # a job: the unemployed move to employed
            K_B = [1.0 0.0; 0.0 1.0],                 # another week of search
            cost_scale = 1 / r,
            cost = (prob; env) -> -log1p(-min(prob, one(prob) - eps(one(prob)))));   # r·a at p(a) = prob
        p_find = policy((; cell) -> cell.θstar))
    clock    = MarkovStage(layout; axis = :spell,
        transition_matrix = (; status) -> status == :unemp ? advance : stay)
    discount = TimeDiscountingStage(layout; β = p.β)

    return turnover ∘ arrive ∘ consume ∘ search ∘ clock ∘ discount
end


# Contracts (plain data) #
#------------------------#

"The env consumed by the chain: a contract of benefits `b` and taxes `τ` by week of the spell."
contract_env(b, τ) = (; b, τ)

"The benchmark system: `replacement·w` for the first `weeks` weeks of a spell, nothing after, no tax."
benchmark_contract(p = hopenhayn_nicolini_params) =
    contract_env([d <= p.weeks ? p.replacement * p.w : 0.0 for d in 1:p.N_spell], zeros(p.N_spell))

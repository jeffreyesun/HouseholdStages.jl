##################################################################
# Kaplan–Violante (2010) — how much consumption insurance?        #
##################################################################

# Households live from 25 to 84, work until 59 and then draw a pension. Log
# earnings are a deterministic age profile plus a random-walk permanent
# component z and an iid transitory component ε. A finite life keeps the
# random walk on a bounded grid. The permanent increment η is its own iid axis,
# drawn first and then added to z, so the consumption response to this
# period's η can be read off the cross-section: η is independent of everything
# the household carries into the period. The stationary cross-section of all
# cohorts is the steady state of one household block:
#
#     Draw η ∘ Add η to z ∘ Draw ε ∘ Receipt ∘ ConsumptionSavings ∘ Aging ∘ Birth
#
# Draw η             — `MarkovStage` on `:eta`, iid three-point increment.
# Add η to z         — `MarkovStage` on `:perm`, a shift matrix per (eta, age):
#                      z moves one grid step with η, and is frozen in retirement.
# Draw ε             — `MarkovStage` on `:transitory`, iid.
# Receipt            — `WealthChangeStage`: (1+r)·a + earnings, or the pension.
# ConsumptionSavings — `ConsumptionSavingsStage`, CRRA; no borrowing.
# Aging              — `AdvanceAgeStage`, the oldest leave.
# Birth              — `EntryStage`, 25-year-olds with no wealth and an initial
#                      draw of z.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct KVParams
    β      :: Float64 = 0.97
    σ      :: Float64 = 2.0
    r      :: Float64 = 0.03
    N      :: Int     = 60             # ages 25 … 84
    N_work :: Int     = 35             # ages 25 … 59
    σ²_η   :: Float64 = 0.01           # permanent increment
    σ²_ε   :: Float64 = 0.05           # transitory shock
    σ²_z0  :: Float64 = 0.15           # permanent component at 25
    N_z    :: Int     = 9
    z_max  :: Float64 = 2.0            # the z grid is [−z_max, z_max]
    κ1     :: Float64 = 0.05           # age profile of log earnings: κ1·t − κ2·t²
    κ2     :: Float64 = 0.001
    repl   :: Float64 = 0.5            # pension: replacement of last-age earnings at z
    N_w    :: Int     = 50
    w_max  :: Float64 = 150.0
end

Base.Broadcast.broadcastable(p::KVParams) = Ref(p)

const kv_params = KVParams()


# Income process as plain data #
#------------------------------#

"The permanent-component grid."
z_grid(p=kv_params) = collect(range(-p.z_max, p.z_max; length = p.N_z))

"Grid step of z; η moves z by one step."
z_step(p=kv_params) = 2p.z_max / (p.N_z - 1)

"Probability of an up (and of a down) step, so the lattice walk has variance `σ²_η` a year."
η_prob(p=kv_params) = p.σ²_η / (2 * z_step(p)^2)

"The iid increment: one step down, none, one step up."
η_levels(p=kv_params) = [-1, 0, 1]
η_dist(p=kv_params) = [η_prob(p), 1 - 2η_prob(p), η_prob(p)]

"The iid transitory shock: three points with probabilities ¼, ½, ¼ and variance `σ²_ε`."
ε_grid(p=kv_params) = sqrt(2p.σ²_ε) .* [-1.0, 0.0, 1.0]
ε_dist(p=kv_params) = [0.25, 0.5, 0.25]

"Column-stochastic shift of z by `step` grid points, held at the edges; the identity in retirement."
function z_shift(step, age, p=kv_params)
    n = p.N_z
    K = zeros(n, n)
    for i in 1:n
        K[age <= p.N_work ? clamp(i + step, 1, n) : i, i] = 1.0
    end
    return K
end

"Initial distribution of z: a normal of variance `σ²_z0` binned onto the grid."
function z0_dist(p=kv_params)
    π = exp.(-z_grid(p) .^ 2 ./ (2p.σ²_z0))
    return π ./ sum(π)
end

"Log earnings age profile."
age_profile(age, p=kv_params) = exp(p.κ1 * (age - 1) - p.κ2 * (age - 1)^2)

"Non-asset income: earnings while working, the pension after."
nonasset_income(z, ε, age, p=kv_params) =
    age <= p.N_work ? age_profile(age, p) * exp(z + ε) : p.repl * age_profile(p.N_work, p) * exp(z)


"Log consumption, zero on the zero-cash node where no mass sits and consumption is zero."
log_consumption(c) = c > 0 ? log(c) : 0.0


# Household block #
#-----------------#

"""
The Kaplan–Violante household block on `(wealth, perm, eta, transitory, age)`, with log consumption
and mass by (eta, transitory, age), assets by age and aggregate wealth attached.
"""
function kv_household(p=kv_params)
    iid(π) = repeat(π, 1, length(π))                       # column-stochastic, every column the same
    layout = GriddedLayout(
        :wealth     => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :perm       => Discrete(z_grid(p)),
        :eta        => Discrete(η_levels(p)),
        :transitory => Discrete(ε_grid(p)),
        :age        => Discrete(collect(1:p.N)),
    )
    newborns = zeros(layout_size(layout))
    newborns[1, :, 2, 2, 1] .= z0_dist(p) ./ p.N

    draw_η  = MarkovStage(layout; axis = :eta, transition_matrix = iid(η_dist(p)))
    add_η   = MarkovStage(layout; axis = :perm, transition_matrix = (; eta, age) -> z_shift(eta, age, p))
    draw_ε  = MarkovStage(layout; axis = :transitory, transition_matrix = iid(ε_dist(p)))
    receipt = WealthChangeStage(layout;
        wealth_post = (; wealth, perm, transitory, age, env) -> (1 + env.r) * wealth + nonasset_income(perm, transitory, age, p))
    savings = with_moments(ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)));
                           logc = at_start((; wealth, cell) -> log_consumption(wealth - cell.destinations); by = (:eta, :transitory, :age)),
                           mass = at_start(1.0; by = (:eta, :transitory, :age)))
    aging   = AdvanceAgeStage(layout; absorb_top = false)
    birth   = EntryStage(layout; entry = newborns)

    hh = draw_η ∘ add_η ∘ draw_ε ∘ receipt ∘ savings ∘ aging ∘ birth
    return with_moments(hh; A = at_start(:wealth), A_by_age = at_start(:wealth; by = :age))
end

"The exogenous environment: the interest rate."
kv_env(p=kv_params) = (; p.r)

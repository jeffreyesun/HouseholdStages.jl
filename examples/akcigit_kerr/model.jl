##########################################################################
# Akcigit and Kerr (2018) — internal and external research                #
##########################################################################

# A firm holds `n` product lines at a common quality `q`, earning `π·q` on each. It has two research
# margins. Internal research improves its own products: with probability `θ_I`, chosen at a convex
# cost `c_I·θ_I²/2`, its quality rises one step, which raises the profit on all `n` lines. External
# research takes over another firm's product: with probability `θ_E`, chosen at cost `c_E·θ_E²/2`,
# the firm adds a line. The gain from internal research grows with the number of lines it is spread
# over, the gain from a new line does not, so large firms lean toward improving their own products.
# Quality becomes obsolete one step at a time, each line is lost to creative destruction at rate
# `μ`, a firm with no lines exits, and entrants arrive with one line at the median quality.
#
# Firm block, in time order:
#
#   Profit ∘ Internal ∘ External ∘ Discount ∘ Obsolescence ∘ Destruction ∘ Entry

using HouseholdStages


# Parameters #
#------------#

@kwdef struct AkcigitKerrParams
    β     :: Float64 = 0.95
    π     :: Float64 = 1.0                       # profit per line per unit of quality
    λ     :: Float64 = 0.10                      # quality step
    N_q   :: Int     = 15                        # quality levels 1, 1 + λ, …
    δ_q   :: Float64 = 0.20                      # probability quality falls a step
    μ     :: Float64 = 0.08                      # probability a line is lost to creative destruction
    c_I   :: Float64 = 30.0                      # internal research cost c_I·θ²/2
    c_E   :: Float64 = 60.0                      # external research cost c_E·θ²/2
    N_max :: Int     = 20                        # largest firm on the grid
end

Base.Broadcast.broadcastable(p::AkcigitKerrParams) = Ref(p)

const akcigit_kerr_params = AkcigitKerrParams()


# Transitions #
#-------------#

"`[after, before]` matrix moving up one level, the top level staying where it is."
step_up_matrix(N) = [n′ == min(n + 1, N) ? 1.0 : 0.0 for n′ in 1:N, n in 1:N]

"`[after, before]` identity: every level stays."
stay_matrix(N) = [n′ == n ? 1.0 : 0.0 for n′ in 1:N, n in 1:N]

"`[after, before]` matrix moving down one level with probability `δ`, the bottom level staying."
obsolescence_matrix(N, δ) = (1 - δ) .* stay_matrix(N) .+ δ .* [n′ == max(n - 1, 1) ? 1.0 : 0.0 for n′ in 1:N, n in 1:N]

"""
`[after, before]` matrix of creative destruction: each of a firm's `n` lines survives with
probability `1 − μ`, independently. A firm left with no lines exits, so column `n` sums to `1 − μⁿ`.
"""
destruction_matrix(N, μ) =
    [n′ <= n ? binomial(n, n′) * (1 - μ)^n′ * μ^(n - n′) : 0.0 for n′ in 1:N, n in 1:N]


# Firm chain assembly #
#---------------------#

"""
Build the two-margin research block. Entrants arrive with one line at the median quality, mass
`env.entry`. Each research stage carries, by size, the mass entering it, its chosen probability and
its spending.
"""
function akcigit_kerr_firm(p = akcigit_kerr_params)
    q_grid = 1 .+ p.λ .* (0:p.N_q-1)
    layout = GriddedLayout(:lines   => Discrete(collect(1:p.N_max)),
                           :quality => Discrete(collect(q_grid)))
    median = (p.N_q + 1) ÷ 2

    profit   = UtilityStage(layout; utility = (; lines, quality) -> p.π * lines * quality)
    internal = with_moments(
        MixingStage(layout; axis = :quality, cost_scale = p.c_I,
                    K_A = step_up_matrix(p.N_q), K_B = stay_matrix(p.N_q));
        firms_in   = at_start(1.0;                                   by = :lines),
        θ_internal = at_start((; cell) -> cell.θstar;                by = :lines),
        internal   = at_start((; cell) -> p.c_I * cell.θstar^2 / 2;  by = :lines))
    external = with_moments(
        MixingStage(layout; axis = :lines, cost_scale = p.c_E,
                    K_A = step_up_matrix(p.N_max), K_B = stay_matrix(p.N_max));
        θ_external = at_start((; cell) -> cell.θstar;                by = :lines),
        external   = at_start((; cell) -> p.c_E * cell.θstar^2 / 2;  by = :lines))
    discount = TimeDiscountingStage(layout; β = p.β)
    obsolete = MarkovStage(layout; axis = :quality, transition_matrix = obsolescence_matrix(p.N_q, p.δ_q))
    destroy  = MarkovStage(layout; axis = :lines,   transition_matrix = destruction_matrix(p.N_max, p.μ))
    entry    = EntryStage(layout; entry = (; lines, quality, env) ->
                          lines == 1 && quality == q_grid[median] ? env.entry : 0.0)

    firm = profit ∘ internal ∘ external ∘ discount ∘ obsolete ∘ destroy ∘ entry
    return with_moments(firm;
        mass    = at_end(1.0),
        firms   = at_end(1.0; by = :lines),
        lines   = at_end(:lines),
        quality = at_end(:quality))
end

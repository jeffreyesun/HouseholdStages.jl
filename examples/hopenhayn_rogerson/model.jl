###########################################################################
# Hopenhayn and Rogerson (1993) — entry, exit and employment under a firing tax #
###########################################################################

# A firm's state is its productivity `z` and the employment `n` it carried into the period. Each
# period it chooses employment `n′`, paying a firing tax τ·w per worker it lets go, produces
# z·n′^θ, pays wages and a fixed operating cost, and then decides whether to stay; a firm that exits
# fires its whole workforce and pays the tax on it. Entrants arrive with no workers and draw `z`
# from the invariant distribution.
#
#   Entry ∘ Hire ∘ SetEmployment ∘ Forget ∘ Exit ∘ Discount ∘ Shock
#
# The employment choice lands on an auxiliary `:n_choice` axis, so the reward and the turnover
# moments see the old and the new employment together; `SetEmployment` commits the choice and
# `Forget` sums the auxiliary axis away. The block is solved for one unit of entrant mass; the
# free-entry condition that pins the wage and the household that pins the entrant mass are the
# caller's outer loop (steady_state.jl).

using HouseholdStages
using SpecialFunctions: erf


# Parameters #
#------------#

@kwdef struct HopenhaynRogersonParams
    θ     :: Float64 = 0.64                  # decreasing returns to labour
    w     :: Float64 = 1.0                   # wage, pinned by free entry in the outer loop
    τ     :: Float64 = 0.0                   # firing tax per worker, in units of the wage
    c_f   :: Float64 = 0.40                  # per-period fixed operating cost
    r     :: Float64 = 0.05                  # discount rate, β = 1/(1+r)
    M     :: Float64 = 1.0                   # entrant mass per period; the block is linear in it
    ρ_z   :: Float64 = 0.90                  # AR(1) of log productivity
    σ_z   :: Float64 = 0.20
    N_z   :: Int     = 51
    N_n   :: Int     = 40
    n_max :: Float64 = 24.0
end

Base.Broadcast.broadcastable(p::HopenhaynRogersonParams) = Ref(p)

const hopenhayn_rogerson_params = HopenhaynRogersonParams()

"A copy of `p` with the fields in `changes` replaced."
reparam(p::HopenhaynRogersonParams; changes...) =
    HopenhaynRogersonParams(; (k => getfield(p, k) for k in fieldnames(HopenhaynRogersonParams))..., changes...)


# Productivity process #
#----------------------#

"Tauchen discretisation of `x′ = ρx + σε` on `n` evenly spaced states within `m` stationary standard deviations: the grid and the row-stochastic matrix."
function tauchen(ρ::Real, σ::Real, n::Integer; m = 3.0)
    x = collect(range(-m, m; length = n)) .* (σ / sqrt(1 - ρ^2))
    h = x[2] - x[1]
    Φ(u) = (1 + erf(u / sqrt(2))) / 2
    upper(i, j) = j == n ? 1.0 : Φ((x[j] + h / 2 - ρ * x[i]) / σ)
    lower(i, j) = j == 1 ? 0.0 : Φ((x[j] - h / 2 - ρ * x[i]) / σ)
    return x, [upper(i, j) - lower(i, j) for i in 1:n, j in 1:n]
end

"Invariant distribution of a row-stochastic matrix, by power iteration: the entrants' productivity draw."
function invariant_dist(P::AbstractMatrix; iters = 5000)
    π = fill(1 / size(P, 1), size(P, 1))
    for _ in 1:iters
        π = vec(π' * P)
    end
    return π ./ sum(π)
end

productivity_process(p) = ((log_z, P) = tauchen(p.ρ_z, p.σ_z, p.N_z); (exp.(log_z), P))

employment_grid(p) = axis_grid(GriddedLayout(:n => GriddedContinuous(0.0, p.n_max, p.N_n; spacing = :log)), :n)


# Profit and firing cost #
#------------------------#

"Period profit of a firm at productivity `z` that moves from `n` to `n′` workers: output less wages, the fixed cost and the firing tax."
hr_profit(z, n′, n, p) = z * n′^p.θ - p.w * n′ - p.c_f - p.τ * p.w * max(n - n′, 0.0)


# Firm block #
#------------#

"""
The Hopenhayn–Rogerson firm block. `Hire` carries the turnover moments (jobs created and destroyed
by employment changes, the mass of incumbents that keeps its employment) and output; `Exit` carries
the mass, employment and productivity entering and leaving it, whose differences are the exits, the
jobs they destroy and the productivity of the firms that leave.
"""
function hopenhayn_rogerson_firm(p = hopenhayn_rogerson_params)
    z_grid, P_z = productivity_process(p)
    n_grid      = employment_grid(p)
    ν           = invariant_dist(P_z)
    base   = (:z => Discrete(z_grid), :n => GriddedContinuous(n_grid))
    layout = GriddedLayout(base..., :n_choice => Discrete([1]),            :exiting => Discrete([0]))
    full   = GriddedLayout(base..., :n_choice => Discrete(collect(1:p.N_n)), :exiting => Discrete([0]))
    new_n(n_choice) = n_grid[Int(n_choice)]

    g = zeros(p.N_z, p.N_n, 1, 1)
    g[:, 1, 1, 1] .= p.M .* ν                                          # entrants: no workers, z ~ ν

    entry   = EntryStage(layout; entry = g)
    hire    = with_moments(
        ArgmaxStage(layout, full; axis = :n_choice,
            reward = (; z, n) -> reshape([hr_profit(z, n′, n, p) for n′ in n_grid], p.N_n, 1));
        jobs_created   = at_end((; n_choice, n) -> max(new_n(n_choice) - n, 0.0)),
        jobs_destroyed = at_end((; n_choice, n) -> max(n - new_n(n_choice), 0.0)),
        keep_mass      = at_end((; n_choice, n) -> Float64(n > 0 && new_n(n_choice) == n)),
        incumbent_mass = at_end((; n) -> Float64(n > 0)),
        output         = at_end((; z, n_choice) -> z * new_n(n_choice)^p.θ))
    set_n   = WealthChangeStage(full; axis = :n, wealth_post = (; n_choice) -> new_n(n_choice))
    forget  = ForgetfulSumStage(full; axis = :n_choice)
    exit    = with_moments(EndogenousExit(layout; bequest = (; n) -> -p.τ * p.w * n);
        mass_before_exit = at_start(1.0), emp_before_exit = at_start(:n),
        mass_after_exit  = at_end(1.0),   emp_after_exit  = at_end(:n),
        z_before_exit    = at_start(:z),  z_after_exit    = at_end(:z))
    disc    = TimeDiscountingStage(layout; β = 1 / (1 + p.r))
    shock   = MarkovStage(layout; axis = :z, transition_matrix = P_z')

    firm = entry ∘ hire ∘ set_n ∘ forget ∘ exit ∘ disc ∘ shock
    return moments_at_end(firm; mass = 1.0, employment = :n)
end

"The env: nothing beyond the parameters, which carry the wage."
hopenhayn_rogerson_env(p = hopenhayn_rogerson_params) = (; p.r)

"""
Expected value of an entrant, `Σ_z ν(z)·V(z, n = 0)`: the left side of the free-entry condition.
`V` is the solved value at the start of the block, entrants sitting at the first employment node.
"""
entrant_value(V, p) = sum(invariant_dist(productivity_process(p)[2]) .* V[:, 1, 1, 1])

###############################################################
# De Nardi solve — transition path + dynastic closure         #
###############################################################

# Two pieces over the age-slice chain (`model.jl`):
#
#   (1) THE COHORT PASS. `solve_transition_given_env_path!` runs the one-period
#       chain along the per-age env path: backward `a = N…1` with terminal value
#       zero (the warm-glow bequest sits inside the exit stage) seats every age's
#       policy, then the forward sweep pushes the newborn cohort `a = 1…N`. Each
#       age's exit composite leaks the dying fraction; the exit stage's
#       `bequest_w` `at_start` moment reports the assets those deaths bequeath.
#
#   (2) THE DYNASTIC FIXED POINT. The dynasty links the assets the dying bequeath
#       to the assets newborns inherit. We iterate the newborn inherited-wealth
#       distribution `g`: seed a unit cohort with `g` through an `EntryStage`, run
#       the cohort pass, tally the cross-age bequest distribution from the
#       moments, and set the next `g` to it. At the fixed point one death funds
#       one newborn (total bequest mass = total birth mass = 1), so the dynasty is
#       a genuine cross-generation stationary distribution.

include("model.jl")

using Printf

"""
Share of total wealth held by the richest `q` fraction of the population, given
per-wealth-grid population masses `mass_w` (ascending grid `wgrid`). Walks the grid
from the top, accumulating population until the top-`q` mass is reached (splitting
the marginal grid cell), and returns that group's wealth share.
"""
function dn_top_share(wgrid::AbstractVector, mass_w::AbstractVector, q::Real)
    pop   = sum(mass_w)
    total = sum(wgrid .* mass_w)
    (pop ≤ 0 || total ≤ 0) && return NaN
    target = q * pop
    acc_pop = 0.0; acc_wealth = 0.0
    for i in length(wgrid):-1:1
        mass_w[i] ≤ 0 && continue                       # skip empty cells, do NOT stop
        take = min(mass_w[i], target - acc_pop)
        acc_pop    += take
        acc_wealth += take * wgrid[i]
        acc_pop ≥ target - 1e-12 && break               # the top-q population is filled
    end
    return acc_wealth / total
end

"""
Solve the De Nardi dynastic life-cycle model: one `solve_transition_given_env_path!`
over the age-slice chain seats the policies and pushes the newborn cohort through the
life cycle, the exit stage's `bequest_w` moment tallies the bequests, and an outer
fixed point on the newborn inherited-wealth distribution `g` closes the dynasty. Each
dynastic pass seeds newborns with `g` through an `EntryStage` and updates `g` to the
bequest distribution. Returns the seated value, the per-age asset profile and
surviving-mass profile, the pooled cross-sectional wealth distribution, and wealth
moments (mean, top-decile share, total pooled mass).
"""
function de_nardi_solve(p = de_nardi_params; max_outer = 60, tol = 1e-7, verbosity = 1)
    hh     = de_nardi_age_chain(p)
    layout = start_layout(hh)
    nw, nε, N = p.N_w, length(p.ε_grid), p.N

    env_path = [(; r = p.r, y = dn_age_earnings(a, p), age = a) for a in 1:N]
    wgrid    = axis_grid(layout, :wealth)               # ascending wealth grid

    π0  = dn_income_stationary(p)
    g_w = zeros(nw); g_w[1] = 1.0                       # initial guess: newborns start with no inheritance

    Λ_stack       = zeros(nw, nε, N)                    # start-of-age distribution per age
    mass_by_age   = zeros(N)
    age_mean_wlth = zeros(N)
    dyn_gap = NaN
    iters_done = 0
    V = zeros(nw, nε, 1, 1)
    V_finite = true
    moments_last = nothing
    for outer in 1:max_outer
        iters_done = outer
        # Seed newborns with the inherited-wealth distribution `g` ⊗ ergodic income,
        # injected through an EntryStage (the dynastic link's `g`).
        g_field = zeros(nw, nε, 1, 1)
        @views for j in 1:nε
            g_field[:, j, 1, 1] .= g_w .* π0[j]
        end
        entry    = EntryStage(layout; entry = g_field)
        backward!(entry, zeros(nw, nε, 1, 1), NamedTuple())          # seat g
        Λ_0      = copy(forward!(entry, zeros(nw, nε, 1, 1)))        # newborns = g_field

        # The cohort pass: backward induction `a = N…1` and the forward cohort sweep
        # `a = 1…N`, each age on its own env; the exit moment pairs with its inflow.
        path = solve_transition_given_env_path!(hh, env_path;
                                                Λ_0, V_T = zeros(nw, nε, 1, 1))
        V        = path.V_path[1]
        V_finite = all(isfinite, V)
        moments_last = path.moments_path

        bequest_w = zeros(nw)
        for a in 1:N
            mp = path.moments_path[a]
            Λ_a = path.Λ_path[a]
            Λ_stack[:, :, a] .= dropdims(Λ_a; dims = (3, 4))
            mass_by_age[a]   = mp.mass
            age_mean_wlth[a] = mp.mass > 0 ? mp.wealth_total / mp.mass : 0.0
            bequest_w .+= mp.bequest_w
        end

        g_new   = bequest_w ./ sum(bequest_w)
        dyn_gap = maximum(abs, g_new .- g_w)
        g_w     = g_new
        dyn_gap < tol && break
    end

    # Moments — pooled cross-section over living ages (mass shrinks with age) #
    #-----------------------------------------------------------------------#
    pooled_w    = reduce(+, (mp.wealth_marginal for mp in moments_last))
    total_mass  = sum(pooled_w)
    mean_wealth = sum(wgrid .* pooled_w) / total_mass
    top10 = dn_top_share(wgrid, pooled_w, 0.10)
    top1  = dn_top_share(wgrid, pooled_w, 0.01)

    if verbosity > 0
        @printf "De Nardi dynastic life cycle (N = %d, σ = %.1f, r = %.3f, β = %.3f, φ = %.1f, κ = %.1f)\n" N p.σ p.r p.β p.φ p.κ
        @printf "  dynastic closure        : %d iters, final |Δg| = %.2e\n" iters_done dyn_gap
        @printf "  V finite                : %s\n" V_finite
        @printf "  newborn mass / total pop: %.4f / %.4f\n" mass_by_age[1] total_mass
        @printf "  surviving mass age 1→N  : %.4f → %.4f\n" mass_by_age[1] mass_by_age[N]
        @printf "  mean wealth (pooled)    : %.4f\n" mean_wealth
        @printf "  asset profile 1/peak/N  : %.3f / %.3f (age %d) / %.3f\n" age_mean_wlth[1] maximum(age_mean_wlth) argmax(age_mean_wlth) age_mean_wlth[N]
        @printf "  top 10%% wealth share    : %.4f\n" top10
        @printf "  top 1%%  wealth share    : %.4f\n" top1
    end

    return (; V, Λ = Λ_stack, mean_wealth, top10, top1,
              total_mass, mass_by_age, age_mean_wealth = age_mean_wlth,
              g = g_w, dyn_gap, iters = iters_done)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving De Nardi dynastic life-cycle household…")
    @time de_nardi_solve()
end

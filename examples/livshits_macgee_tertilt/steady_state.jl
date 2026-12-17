###############################################################
# Livshits–MacGee–Tertilt solve — finite-horizon bankruptcy    #
###############################################################

# A life-cycle bankruptcy model is NOT a stationary steady state: the solve is
# a backward sweep over ages threading the continuation value, then a forward
# cohort simulation. Both are `solve_transition_given_env_path!`, run on the
# block along an age-indexed `env` path. Two finite-horizon points:
#
#   (i)  the per-age `env` carries the age-earnings hump `y(age)`;
#   (ii) the terminal continuation forbids DYING IN DEBT: with no bequest,
#        the period-(N+1) value is `0` for non-negative estates and a large
#        negative for negative assets, so the last-period household either
#        repays to a non-negative position or files. This is the terminal
#        array the solver is handed, not a stage.
#
# The household block itself (`model.jl`) is library stages with no bespoke
# stage. Prices are exogenous (risk-free unit bond, partial equilibrium).

include("model.jl")

using Printf

"""
Per-age `env` for the LMT household: the deterministic age-earnings hump
`y(age)`, the exogenous rate `r`, and the garnishment `λ`, all read by the
receipt closure.
"""
lmt_env_age(a::Integer, p = lmt_params) = (; p.r, p.λ, y = age_earnings(a, p))

"""
Solve the Livshits–MacGee–Tertilt life-cycle bankruptcy household by one
transition-path solve along the age-indexed `env` path, then report the
cross-sectional mean assets, the excluded share, the by-age excluded stock
share, and the by-age filing hazard.

The solver's backward sweep is the finite-horizon backward induction: with the
no-negative-estate terminal continuation (`V_{N+1} = 0` for `a ≥ 0`, a large
negative for `a < 0`) it threads age-(a+1)'s continuation into age-a's block,
seating each age's file/repay and savings policies. Its forward sweep pushes a
unit cohort of newborns (zero wealth, ergodic income, good standing) from age 1
to age `N`. Each age's block reports its moments against the cohort entering
it, so `mean_assets` and `excluded_rate` are age profiles and the filing hazard
is `filed / good`; each age-slice carries unit mass, so cross-sectional means
are their averages over the `N` ages.
"""
function lmt_solve(p = lmt_params; verbosity = 1)
    hh         = lmt_household(p)
    in_layout  = start_layout(hh)
    na, nε, ns = layout_size(in_layout)
    N = p.N

    # Wealth grid and the newborn (zero-wealth) index.
    wgrid    = collect(axis_grid(in_layout, :wealth))
    born_idx = argmin(abs.(wgrid))

    env_path = [lmt_env_age(a, p) for a in 1:N]

    # Terminal continuation — no bequest, and no dying in debt #
    #----------------------------------------------------------#
    V_T = zeros(na, nε, ns)
    V_T[wgrid .< -1e-9, :, :] .= -1e8

    # Newborn cohort — zero wealth, ergodic income, good standing #
    #-------------------------------------------------------------#
    Λ_0 = zeros(na, nε, ns)
    Λ_0[born_idx, :, 1] .= income_stationary(p)

    res = solve_transition_given_env_path!(hh, env_path; Λ_0, V_T)

    V_stack = cat(res.V_path[1:N]...; dims = 4)
    Λ_stack = cat(res.Λ_path[1:N]...; dims = 4)

    # Moments — each age pairs its moments with the cohort entering it #
    #------------------------------------------------------------------#
    m = res.moments_path
    mean_assets_xsec   = sum([x.mean_assets   for x in m]) / N
    excluded_rate_xsec = sum([x.excluded_rate for x in m]) / N
    excluded_by_age    = [x.excluded_rate for x in m]
    filing_hazard      = [x.good > 0 ? x.filed / x.good : 0.0 for x in m]

    if verbosity > 0
        @printf "Livshits–MacGee–Tertilt life-cycle bankruptcy (N = %d, σ = %.1f, r = %.3f, β = %.3f)\n" N p.σ p.r p.β
        @printf "  borrowing limit a_min   : %.3f   (garnishment λ = %.2f, readmit ψ = %.2f, stigma χ = %.3f)\n" p.a_min p.λ p.ψ p.χ
        @printf "  per-age cohort mass     : min %.6f, max %.6f (target 1.0)\n" minimum(sum(Λ_stack; dims = (1, 2, 3))) maximum(sum(Λ_stack; dims = (1, 2, 3)))
        @printf "  V finite (a≥0 region)   : %s\n" all(isfinite, @view V_stack[wgrid .>= -1e-9, :, :, :])
        @printf "  mean assets (x-section) : %.4f\n" mean_assets_xsec
        @printf "  excluded share          : %.4f\n" excluded_rate_xsec
        @printf "  filing hazard min/max   : %.4f / %.4f (peak hazard at age %d)\n" minimum(filing_hazard) maximum(filing_hazard) argmax(filing_hazard)
        @printf "  excluded share by age   : age 1 %.4f, peak %.4f (at age %d), final %.4f\n" excluded_by_age[1] maximum(excluded_by_age) argmax(excluded_by_age) excluded_by_age[N]
    end

    return (; V = V_stack, Λ = Λ_stack,
              mean_assets = mean_assets_xsec, excluded_rate = excluded_rate_xsec,
              excluded_by_age, filing_hazard)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving Livshits–MacGee–Tertilt life-cycle bankruptcy household…")
    @time lmt_solve()
end

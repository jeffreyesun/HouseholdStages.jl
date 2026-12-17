###############################################################
# Conesa–Krueger solve — finite-horizon OLG + PAYG balance     #
###############################################################

# The block carries age as a state: `AdvanceAgeStage` ages every household and
# `EntryStage` injects the newborn cohort, so the block's stationary `V`/`Λ`
# solve IS the finite-horizon life cycle — `V` the backward induction from the
# death of the oldest cohort, `Λ` the cohort cross-section. ON TOP of that, the
# unfunded PAYG social-security system must balance: the flat benefit `b` is
# pinned by `b · (#retired cohorts) = τ · (aggregate labor earnings)`.
# Because `b` enters retirees' receipt (hence the block's solve), this is a
# fixed point in `b` — a plain outer loop (the same status as a tatonnement on
# K̄), rolled here as example code. The household block itself (`model.jl`) is
# a `∘`-composition of existing stages with no bespoke stage.

include("model.jl")

using Printf

"Env for the block at benefit `b`: the exogenous rate and the flat SS benefit."
ck_env(b::Float64, p = conesa_krueger_params) = (; p.r, benefit = b)

"""
Aggregate labor earnings `E = Σ_{working ages} y(a)·⟨ε, Λ_a⟩` from the block's
by-age mean-productivity moments; each age carries a unit cohort. `E` feeds the
PAYG balance `b = τ·E / #retirees`.
"""
aggregate_earnings(m, p = conesa_krueger_params) =
    sum(age_earnings(a, p) * m.mean_productivity[a] for a in 1:p.retire_age)

"""
Solve the Conesa–Krueger OLG steady state. With `balance = true`, iterate the
unfunded PAYG benefit `b` to budget balance — `b = τ·E / R` where `E` is
aggregate labor earnings and `R = N − retire_age` is the number of retired
cohorts (each of unit mass) — re-running the block's stationary solve each
iteration until `b` converges. With `balance = false`, the benefit is fixed at
`b0` (pure partial equilibrium). Reports the wealth profile, cross-sectional
mean wealth, and (when balancing) the equilibrium benefit and replacement rate.
"""
function conesa_krueger_solve(p = conesa_krueger_params; balance = true, b0 = 0.3,
                              tol = 1e-6, maxit = 100, verbosity = 1)
    hh = conesa_krueger_household(p)
    N  = p.N
    R  = N - p.retire_age                          # number of retired cohorts (unit mass each)

    b     = b0
    V     = Λ = nothing
    iters = 0
    res   = nothing
    if balance
        for it in 1:maxit
            iters = it
            res   = isnothing(V) ? solve_steady_state_given_env!(hh, ck_env(b, p)) :
                                   solve_steady_state_given_env!(hh, ck_env(b, p); V_init = V, Λ_init = Λ)
            (; V, Λ) = res
            b_new = p.τ * aggregate_earnings(res.moments, p) / R
            Δ     = abs(b_new - b)
            b     = b_new
            Δ < tol && break
        end
    else
        res = solve_steady_state_given_env!(hh, ck_env(b, p))
        (; V, Λ) = res
    end

    m = res.moments
    age_mean_wealth  = m.mean_wealth
    mean_wealth_xsec = sum(age_mean_wealth) / N
    E                = aggregate_earnings(m, p)

    # Average lifetime peak earnings, for the replacement rate b / (peak wage).
    peak_wage = age_earnings(p.peak_age, p) * sum(income_stationary(p) .* p.ε_grid)

    if verbosity > 0
        @printf "Conesa–Krueger OLG (N = %d, retire @ %d, σ = %.1f, r = %.3f, τ = %.2f)\n" p.N p.retire_age p.σ p.r p.τ
        @printf "  PAYG balance            : %s (%d iters)\n" (balance ? "on" : "off (fixed b)") iters
        @printf "  benefit b               : %.4f   (replacement rate b/peak-wage = %.3f)\n" b (b / peak_wage)
        @printf "  per-age cohort mass     : min %.6f, max %.6f (target 1.0)\n" minimum(sum(res.Λ; dims = (1, 2))) maximum(sum(res.Λ; dims = (1, 2)))
        @printf "  V finite                : %s\n" all(isfinite, res.V)
        @printf "  mean wealth (x-section) : %.4f\n" mean_wealth_xsec
        @printf "  wealth at age 1 / peak  : %.4f / %.4f (peak at age %d)\n" age_mean_wealth[1] maximum(age_mean_wealth) argmax(age_mean_wealth)
        @printf "  wealth at final age %d   : %.4f\n" N age_mean_wealth[N]
        @printf "  aggregate labor earnings: %.4f   (total benefits paid = %.4f)\n" E (b * R)
    end

    # The savings policy on (wealth, income, age), sliced by age.
    policies = [res.policies.b_next[:, :, a:a] for a in 1:N]

    return (; b, V = res.V, Λ = res.Λ, mean_wealth = mean_wealth_xsec,
              age_mean_wealth, E, balance_iters = iters, policies)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving Conesa–Krueger OLG with PAYG social security…")
    @time conesa_krueger_solve()
end

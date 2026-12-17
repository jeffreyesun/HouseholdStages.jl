##################################################################
# Auerbach–Kotlikoff (1987) — stationary OLG general equilibrium    #
##################################################################

# Tâtonnement on the capital–labor ratio κ: prices and the balanced pension at
# κ, the stationary cross-section of the N cohorts at those prices, the capital
# it supplies, a damped update. Solved twice, with and without the PAYG
# pension, to show the crowding out of capital that A–K measured.

include("model.jl")

using Printf

"Solve the stationary OLG equilibrium by damped tâtonnement on the capital–labor ratio."
function ak_steady_state(p=ak_params; κ_init=4.0, damping=0.3, tol=1e-5, maxiter=200)
    hh = ak_household(p)
    L  = labor_supply(p)
    κ  = κ_init
    local res, env

    err = Inf
    iters = 0
    while err >= tol
        env = ak_prices(κ, p)
        res = solve_steady_state_given_env!(hh, env)
        κ_implied = res.moments.K / L

        err = abs(κ_implied - κ)
        κ += damping * (κ_implied - κ)

        iters += 1
        @assert iters <= maxiter
    end

    (; K, pop) = res.moments
    A_by_age = p.N .* res.moments.A_by_age                  # each cohort has mass 1/N: per capita
    C_by_age = p.N .* res.moments.C_by_age
    return (; κ, env, K, L, pop, A_by_age, C_by_age, ΣΛ = sum(res.Λ))
end

"Print the headline numbers of one equilibrium."
function report(s, p)
    peak = argmax(s.A_by_age)
    @printf "  τ = %.2f: r = %.4f, w = %.4f, pension b = %.4f\n" p.τ s.env.r s.env.w s.env.b
    @printf "    K = %.4f, L = %.4f, K/Y = %.3f, ΣΛ = %.6f\n" s.K s.L s.κ^(1 - p.α) s.ΣΛ
    @printf "    assets by age: birth %.3f, peak %.3f at age %d (retirement after %d), last %.3f\n" s.A_by_age[1] s.A_by_age[peak] peak p.N_work s.A_by_age[end]
    @printf "    consumption: age 1 %.3f, age %d %.3f, last %.3f\n" s.C_by_age[1] p.N_work s.C_by_age[p.N_work] s.C_by_age[end]
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Auerbach–Kotlikoff stationary OLG equilibrium")
    p_ss  = ak_params
    p_no  = AKParams(τ = 0.0)
    @time s_ss = ak_steady_state(p_ss)
    s_no = ak_steady_state(p_no)
    report(s_ss, p_ss)
    report(s_no, p_no)
    @printf "  PAYG pension crowds out capital: K falls %.1f%% (r rises %.2f pp)\n" 100 * (1 - s_ss.K / s_no.K) 100 * (s_ss.env.r - s_no.env.r)
end

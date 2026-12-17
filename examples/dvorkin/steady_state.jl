###########################################################################
# Dvorkin (2014) — steady state and a sectoral shock                       #
###########################################################################

# Wages are fixed by the caller. The driver solves the steady state at equal sector
# wages, checks that unemployment rises with the separation rate δ, then follows the
# economy from that steady state to the one at which sector 1's wage is permanently
# lower by `shock`: workers leave sector 1 through unemployment and find work in the
# other sectors, and aggregate unemployment rises while they reallocate.

include("model.jl")

using Printf

"Solve the Dvorkin block at sector wages `w`."
function dvorkin_steady_state(p = dvorkin_params, w = p.w)
    hh  = dvorkin_household(p)
    res = solve_steady_state_given_env!(hh, dvorkin_env(w))
    return (; hh, res.V, res.Λ, res.moments, res.history)
end

"Sector wages after a permanent change `shock` to sector 1's wage."
shocked_wages(p = dvorkin_params) = [p.w[1] * (1 + p.shock); p.w[2:end]]

"The economy's path from steady state `ss` to the steady state `ss_new` at the shocked wages."
function dvorkin_reallocation(ss, ss_new, p = dvorkin_params; T = 120)
    path = fill(dvorkin_env(shocked_wages(p)), T)
    return solve_transition_given_env_path!(ss.hh, path; Λ_0 = ss.Λ, V_T = ss_new.V).moments_path
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = dvorkin_params
    @time begin
        ss     = dvorkin_steady_state(p)
        ss_new = dvorkin_steady_state(p, shocked_wages(p))
        path   = dvorkin_reallocation(ss, ss_new, p)
        sweep  = [(δ, dvorkin_steady_state(DvorkinParams(; δ)).moments.unemployment) for δ in (0.0, 0.03, 0.1)]
    end
    m, m′ = ss.moments, ss_new.moments
    println("Dvorkin steady state at equal wages $(p.w):")
    @printf "  ΣΛ             = %.6f\n" sum(ss.Λ)
    @printf "  unemployment   = %.4f\n" m.unemployment
    @printf "  employment s1/s2/s3 = %.4f / %.4f / %.4f\n" m.E_s1 m.E_s2 m.E_s3

    println("\nSteady-state unemployment by separation rate δ:")
    for (δ, u) in sweep
        @printf "  δ = %.2f   unemployment = %.4f\n" δ u
    end

    println("\nSteady state after a permanent $(round(Int, -100p.shock))% fall in sector 1's wage:")
    @printf "  ΣΛ             = %.6f\n" sum(ss_new.Λ)
    @printf "  unemployment   = %.4f\n" m′.unemployment
    @printf "  employment s1/s2/s3 = %.4f / %.4f / %.4f\n" m′.E_s1 m′.E_s2 m′.E_s3

    println("\nThe path between them:")
    println("  period   unemployment   unemployed s1   employed s1    employed s2")
    for t in (1, 2, 3, 5, 10, 20, 40, 80, 120)
        mt = path[t]
        @printf "  %6d   %12.4f   %13.4f   %11.4f   %11.4f\n" t mt.unemployment mt.U_s1 mt.E_s1 mt.E_s2
    end
    peak = argmax(mt.unemployment for mt in path)
    @printf "  peak unemployment %.4f in period %d\n" path[peak].unemployment peak
end

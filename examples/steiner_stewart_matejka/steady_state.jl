#########################################################################
# Dynamic rational inattention steady state — SSM (2017)                #
#########################################################################

# Payoffs are exogenous, so no price clears. What closes the model is the
# default rule: p(a | a₋) must equal the frequency with which the agent picks
# a after a₋. The caller iterates on it around the inner V/Λ solve: solve at
# the current rule, read the block's consecutive-action frequencies off the
# stationary distribution, damp toward them, repeat.
#
# The benchmark is static rational inattention (Matějka–McKay): the same
# block with a default that ignores the previous action, p(a | a₋) = q(a),
# made consistent with the unconditional action share.

include("model.jl")

using Printf

"The dynamic default `p(a | a₋)`: each row of `J` normalised."
conditional_default(J) = J ./ sum(J; dims = 2)

"The static default `q(a)`, the same for every previous action."
unconditional_default(J) = repeat(sum(J; dims = 1) ./ sum(J), size(J, 1))

"""
Solve the steady state at Shannon cost `λ` with the default rule made consistent with behaviour:
`dynamic = true` conditions it on the previous action (SSM), `false` makes it the unconditional
share (static RI). Returns the solve, the converged default, and the inertia statistics.
"""
function ssm_steady_state(p = ssm_params; λ = p.λ, dynamic = true,
                          damping = 0.5, tol = 1e-9, max_iter = 500)
    hh       = ssm_household(p)
    default  = fill(1 / p.n, p.n, p.n)
    update   = dynamic ? conditional_default : unconditional_default
    res, err, iters = nothing, Inf, 0

    while iters < max_iter && err > tol
        env  = (; λ, C = attention_cost(default, λ))
        res  = isnothing(res) ? solve_steady_state_given_env!(hh, env) :
                                solve_steady_state_given_env!(hh, env; V_init = res.V, Λ_init = res.Λ)
        new  = update(res.moments.pair_freq)
        err  = maximum(abs, new .- default)
        default = (1 - damping) .* default .+ damping .* new
        iters += 1
    end
    err > tol && @warn "Default rule not converged at λ = $λ after $iters iterations (err = $err)."

    J = res.moments.pair_freq
    m = res.moments
    return (; res.V, res.Λ, m, default, iters,
              repeat_share  = m.repeat_share,
              repeat_from_Λ = sum(J[a, a] for a in 1:p.n),
              accuracy      = m.accuracy,
              status_quo    = m.stuck_share / m.moved_share,   # P(repeat | state moved off it)
              p_stay = default[1, 1], share = m.action_mass)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = ssm_params
    println("Dynamic rational inattention (β = $(p.β), ρ = $(p.ρ), n = $(p.n))")
    @printf "Full-information repeat probability (= ρ) = %.3f, unconditional action share = %.3f\n\n" p.ρ 1 / p.n

    @time r = ssm_steady_state(p)
    @printf "λ = %.2f: ΣΛ = %.8f, iterations on the default = %d\n" p.λ sum(r.Λ) r.iters
    @printf "  repeat share: moment %.6f, from Λ %.6f\n" r.repeat_share r.repeat_from_Λ
    @printf "  default p(a | a₋ = a) = %.4f vs unconditional share %.4f\n" r.p_stay r.share[1]
    @printf "  P(a = ω) = %.4f, P(repeat | ω moved off a₋) = %.4f\n\n" r.accuracy r.status_quo

    println("Status-quo bias vs Shannon cost λ (full information: P(repeat | ω moved) = 0, P(a = ω) = 1)")
    println("            dynamic default (SSM)           static default (Matějka–McKay)")
    println("     λ    repeat  P(a=ω)  P(rep|moved)     repeat  P(a=ω)  P(rep|moved)")
    for λ in (0.05, 0.2, 0.5, 1.0, 2.0)
        d = ssm_steady_state(p; λ, dynamic = true)
        s = ssm_steady_state(p; λ, dynamic = false)
        @printf "  %5.2f    %.4f  %.4f  %.4f           %.4f  %.4f  %.4f\n" λ d.repeat_share d.accuracy d.status_quo s.repeat_share s.accuracy s.status_quo
    end
end

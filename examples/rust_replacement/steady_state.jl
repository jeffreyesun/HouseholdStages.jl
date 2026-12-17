######################################################################
# Rust (1987) engine replacement — partial-equilibrium steady state   #
######################################################################

# Costs are exogenous (no market to clear), so the "outer loop" is a single inner
# V/Λ fixed-point solve at the given env. The whole within-period problem — the
# keep/replace choice AND the regeneration — is library stages only; see `model.jl`.
#
# The replacement RATE is read off the block's own choice-leaf moments: the
# logit stage routes the choice-time mass between keep and replace, and the
# moments report the mass it sends to each decision by mileage (`replace_mass`,
# `choice_mass`) and the choice-time mean mileage. The decision-time
# distribution is the one the leading deterioration `MarkovStage` hands the
# choice stage, so no transition is re-pushed by hand.

include("model.jl")

using Printf

"""
Read the per-mileage replacement probability `π(replace | x)` and the aggregate replacement rate from
the block's choice-leaf moments: `replace_mass` is the choice-time mass the logit routes to replace,
`choice_mass` the choice-time mass at each mileage, so their ratio is the conditional probability and
their total is the aggregate rate. Returns `(; π_replace, mean_operating_mileage, replacement_rate)`.
"""
function replacement_probabilities(m)
    π_replace = [c > 0 ? r / c : NaN for (r, c) in zip(m.replace_mass, m.choice_mass)]
    return (; π_replace,
              mean_operating_mileage = m.choice_mileage,
              replacement_rate       = sum(m.replace_mass))
end

"""
Solve the Rust engine-replacement steady state at the exogenous env and report the stationary mileage
mean, the aggregate replacement rate, and the mileage at which replacement becomes more likely than not.
Returns the stationary `(V, Λ)`, the moment, and the replacement diagnostics.
"""
function rust_steady_state(p = rust_params; verbosity = 1)
    hh  = rust_household(p)
    env = rust_env(p)
    res = solve_steady_state_given_env!(hh, env)
    m   = res.moments

    V = vec(res.V)                                           # (mileage, decision=1) → mileage
    Λ = vec(res.Λ)
    rp = replacement_probabilities(m)
    xgrid = collect(range(0.0, p.x_max; length = p.N_x))
    i_half = findfirst(>=(0.5), rp.π_replace)                # first mileage with π(replace) ≥ 1/2
    x_half = i_half === nothing ? NaN : xgrid[i_half]

    if verbosity > 0
        @printf "Rust (1987) engine replacement (β = %.3f, ε = %.2f, RC = %.1f, c1 = %.2f)\n" p.β p.ε p.RC p.c1
        @printf "  mass(Λ)                 = %.6f\n"  sum(Λ)
        @printf "  mean operating mileage  = %.4f  (grid top %.1f)\n"  rp.mean_operating_mileage  p.x_max
        @printf "  mean boundary mileage   = %.4f  (post-reset, ∫x dΛ)\n"  m.mean_mileage
        @printf "  replacement rate        = %.4f per period\n"  rp.replacement_rate
        @printf "  π(replace) crosses ½ at mileage = %.2f\n"  x_half
        @printf "  π(replace) at x=0 / mid / top   = %.4f / %.4f / %.4f\n" rp.π_replace[1] rp.π_replace[(p.N_x+1)÷2] rp.π_replace[end]
        @printf "  V range = [%.2f, %.2f]\n"  minimum(V)  maximum(V)
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, mean_operating_mileage = rp.mean_operating_mileage,
              mean_mileage = m.mean_mileage, replacement_rate = rp.replacement_rate,
              π_replace = rp.π_replace, x_half, history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving Rust (1987) engine-replacement steady state…")
    @time rust_steady_state()
end

##############################################
# Gertler and Karadi (2011) — steady state  #
##############################################

# The spread `R_k − R` is fixed (partial equilibrium). The caller's outer loop closes the
# incentive constraint `θ·φ·n ≤ V(n)`: given a cap `φ̄`, solve the banker's value, read the
# franchise value per unit of net worth `ψ = V(n₀)/n₀`, and set `φ̄ = ψ/θ`. The map is a
# contraction near GK's leverage, so plain iteration converges. The stationary distribution of
# net worth is then solved once at the converged cap.

include("model.jl")

using Printf

"""
GK's closed form for leverage when the incentive constraint binds: `φ = η/(θ − ν)` with
`ν = βΩ(R_k − R)`, `η = βΩR` and `Ω = 1 − σ + σθφ`. Substituting `Ω` gives a quadratic in `φ`;
the smaller root is the stable one.
"""
function gk_closed_form_leverage(p = gertler_karadi_params)
    R, s = 1 / p.β, p.spread
    a = p.β * p.σ * p.θ * s
    b = p.β * p.σ * p.θ * R + p.β * (1 - p.σ) * s - p.θ
    c = p.β * (1 - p.σ) * R
    return (-b - sqrt(b^2 - 4a * c)) / (2a)
end

"Franchise value per unit of net worth at the entrant cell, `V(n₀)/n₀`."
franchise_value(V, p) = V[1, 1, 1] / p.n₀

"""
Close the incentive constraint by iterating `φ̄ ← V(n₀)/(θ·n₀)` on the banker's value, then solve
the stationary net-worth distribution at the converged cap, starting every banker at `n₀`.
"""
function gertler_karadi_steady_state(p = gertler_karadi_params; φ̄ = 3.0, tol = 1e-9, maxiter = 200)
    banker = gertler_karadi_household(p)
    iters  = 0
    for k in 1:maxiter
        iters = k
        vfi   = solve_vfi_steady_state_given_env!(banker, gertler_karadi_env(φ̄, p); tol = 1e-6, maxiter = 10_000)
        φ̄_new = franchise_value(vfi.V, p) / p.θ
        done  = abs(φ̄_new - φ̄) < tol
        φ̄     = φ̄_new
        done && break
    end
    env = gertler_karadi_env(φ̄, p)
    Λ₀  = zeros(layout_size(start_layout(banker)))      # every banker at n₀: no mass starts in the tail
    Λ₀[1, 1, 1] = 1.0
    res = solve_steady_state_given_env!(banker, env; vfi_tol = 1e-6, vfi_maxiter = 10_000,
                                        Λ_init = Λ₀, lambda_tol = 1e-15)
    return (; banker, env, φ̄, iters, res.V, res.Λ, res.moments, res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = gertler_karadi_params
    println("Solving the Gertler–Karadi banker steady state (incentive constraint closed by the caller)…")
    @printf "  β = %.3f, σ = %.3f, θ = %.3f, spread = %.0f bp annual\n" p.β p.σ p.θ 4e4 * p.spread
    @time out = gertler_karadi_steady_state(p)
    (; V, Λ, moments, env, φ̄) = out

    n_grid = axis_grid(start_layout(out.banker), :wealth)
    ψ      = V[:, 1, 1] ./ n_grid
    inner  = n_grid .<= p.n_max * p.n₀ / 1e5            # well below the grid top
    φ_cf   = gk_closed_form_leverage(p)
    Ω      = 1 - p.σ + p.σ * p.θ * φ̄
    g      = net_worth_return(φ̄, env)

    println("\n--- Solve diagnostics ---")
    @printf "  cap iterations / VFI iters / Λ iters : %d / %d / %d\n" out.iters out.history.vfi_iters out.history.lambda_iters
    @printf "  mass ΣΛ                              : %.8f\n" sum(Λ)
    @printf "  mass at the grid top (n = %.0e n₀)  : %.2e\n" p.n_max moments.top_mass

    println("\n--- Leverage and the incentive constraint ---")
    @printf "  leverage cap φ̄ (fixed point)         : %.6f\n" φ̄
    @printf "  GK closed form η/(θ−ν)               : %.6f\n" φ_cf
    @printf "  mean chosen leverage                 : %.6f\n" moments.mean_leverage
    @printf "  share of bankers at the cap          : %.6f\n" moments.share_at_cap
    @printf "  V/n at n₀ ; θ·φ̄                      : %.6f ; %.6f\n" ψ[1] p.θ * φ̄
    @printf "  V/n range for n ≤ 1000 n₀            : [%.6f, %.6f]\n" minimum(ψ[inner]) maximum(ψ[inner])
    @printf "  shadow value of net worth Ω          : %.4f\n" Ω
    @printf "  gross return on net worth            : %.5f per quarter\n" g

    println("\n--- Banking sector ---")
    @printf "  mean net worth E[n]                  : %.4f\n" moments.mean_n
    @printf "  law-of-motion mean (1−σ)n₀/(1−σg)    : %.4f\n" (1 - p.σ) * p.n₀ / (1 - p.σ * g)

    @printf "\n  IC binds (all at cap)        : %s\n" moments.share_at_cap > 1 - 1e-6
    @printf "  V/n constant across n        : %s\n" maximum(ψ[inner]) / minimum(ψ[inner]) - 1 < 1e-4
    @printf "  φ̄ matches GK closed form     : %s\n" abs(φ̄ / φ_cf - 1) < 1e-5
end

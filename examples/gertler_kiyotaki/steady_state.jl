################################################################
# Gertler and Kiyotaki (2010) — partial-equilibrium steady state #
################################################################

# The returns are the caller's, so the outer loop closes the incentive constraint, as in
# Gertler–Karadi: given the caps on divertable assets per unit of net worth, solve `V`, read the
# franchise value `V_h/n` of a banker on each island at the deposit ratio bankers choose, set
# each island's cap to `V_h/(θ·n)`, and repeat. Starting from the caps of a bank worth its net
# worth (`V_h/n = 1`), the caps climb to the smaller root, the one Gertler and Karadi select.

include("model.jl")

using Printf

"""
Value per unit of net worth at the startup net worth, per island and deposit ratio, read off
the solved `V` (the block starts at the interbank choice, island known, deposits in hand).
"""
value_per_networth(V, p) = ((i, n) = startup_node(p); V[i, :, :, 1, 1] ./ n)

"Expected `V/n` over the island draw, per deposit ratio."
expected_value(ν, p) = p.π_i .* ν[INVESTING, :] .+ (1 - p.π_i) .* ν[NONINVESTING, :]

"`V/n` on each island at the deposit ratio bankers choose, and the ex-ante `V/n` before the island draw."
function franchise_values(V, p)
    ν = value_per_networth(V, p)
    d = argmax(expected_value(ν, p))
    return (; ν_I = ν[INVESTING, d], ν_N = ν[NONINVESTING, d], ν̄ = expected_value(ν, p)[d])
end

"""
Solve the island-bank steady state: iterate the caps `[V_I, V_N]/(θ·n)` on divertable assets
until they settle, then solve `Λ` at the fixed point. Returns the bank block, the env, the
solve and the franchise values per island.
"""
function gertler_kiyotaki_steady_state(p = gertler_kiyotaki_params; frictionless::Bool = false,
                                       tol = 1e-9, maxiter = 200, verbosity = 1)
    bank = gertler_kiyotaki_firm(p)
    env  = gertler_kiyotaki_env(p; frictionless)
    V    = nothing
    for it in 1:maxiter
        V    = solve_vfi_steady_state_given_env!(bank, env; V_init = V, tol = 1e-10, maxiter = 20_000).V
        f    = franchise_values(V, p)
        cap  = [f.ν_I, f.ν_N] ./ p.θ
        done = maximum(abs.(cap .- env.cap)) < tol
        env  = merge(env, (; cap))
        done && (verbosity > 0 && println("  caps settle after $it passes"); break)
    end
    res = solve_steady_state_given_env!(bank, env; V_init = V, vfi_tol = 1e-10, vfi_maxiter = 20_000)
    return (; bank, env, res.V, res.Λ, res.history, moments = res.moments, franchise_values(res.V, p)...)
end

"""
The Gertler–Karadi closed form for one representative bank earning spread `s` over deposits:
leverage `φ` is the smaller root of `θφ = β[(1−σ) + σθφ](R + sφ)`.
"""
function gk_closed_form_leverage(p, R, s)
    a = p.β * p.σ * p.θ * s
    b = p.β * (1 - p.σ) * s + p.β * p.σ * p.θ * R - p.θ
    c = p.β * (1 - p.σ) * R
    return (-b - sqrt(b^2 - 4a * c)) / (2a)
end

"Per-bank average of a by-island moment."
per_bank(m, name, h) = getfield(m, name)[h] / m.banks[h]

"Print one case: `V/n` and the balance sheet of the average bank on each island, and the disruption."
function report(name, out, p)
    m = out.moments
    row(label, f) = @printf "  %-26s %12.3f %14.3f\n" label f(INVESTING) f(NONINVESTING)
    @printf "\n--- %s (ω = %.2f) ---\n" name out.env.ω
    @printf "  returns (annual %%): R = %.2f  R_b = %.2f  R_kI = %.2f  R_kN = %.2f\n" (400 .* (getfield.(Ref(out.env), (:R, :R_b, :R_kI, :R_kN)) .- 1))...
    @printf "  mass ΣΛ = %.8f   share on investing islands = %.4f   mean net worth = %.3f\n" sum(out.Λ) m.banks[INVESTING] / sum(m.banks) m.networth
    @printf "  ν̄ (ex-ante V/n) = %.4f   caps on divertable assets / n: %.4f investing, %.4f non-investing\n" out.ν̄ out.env.cap...
    @printf "  %-26s %12s %14s\n" "" "investing" "non-investing"
    row("V/n (franchise value)", h -> h == INVESTING ? out.ν_I : out.ν_N)
    row("leverage  loans / n", h -> per_bank(m, :leverage, h))
    row("deposits / n", h -> per_bank(m, :deposits, h))
    row("interbank borrowing / n", h -> per_bank(m, :interbank, h))
    @printf "  disruption: V/n spread investing − non-investing = %.4f\n" out.ν_I - out.ν_N
end


"""
Whether the frictionless incentive constraint binds up to the deposit grid: chosen leverage `φ`
satisfies `θ·φ ≤ V/n < θ·(φ + Δx_d)`.
"""
function binds_to_one_step(out, p)
    φ = per_bank(out.moments, :leverage, NONINVESTING)
    return p.θ * φ <= out.ν_N + 1e-9 && out.ν_N < p.θ * (φ + p.x_d_grid[2] - p.x_d_grid[1])
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = gertler_kiyotaki_params
    @printf "Gertler–Kiyotaki island banks: β = %.3f, σ = %.3f, θ = %.3f, π_i = %.2f\n" p.β p.σ p.θ p.π_i

    println("\nFrictionless interbank market:")
    @time gk = gertler_kiyotaki_steady_state(p; frictionless = true)
    report("frictionless interbank market", gk, p)
    φ_gk = gk_closed_form_leverage(p, gk.env.R, gk.env.R_b - gk.env.R)
    Δ = p.x_d_grid[2] - p.x_d_grid[1]
    gap = φ_gk - per_bank(gk.moments, :leverage, NONINVESTING)
    @printf "  Gertler–Karadi closed-form leverage = %.3f, %.3f above the grid leverage (%.1f deposit steps of %.2f)\n" φ_gk gap gap / Δ Δ

    println("\nFrictional interbank market:")
    @time fr = gertler_kiyotaki_steady_state(p; frictionless = false)
    report("frictional interbank market", fr, p)

    println("\n--- Checks ---")
    @printf "  frictionless: islands coincide (V/n equal)             : %s\n" isapprox(gk.ν_I, gk.ν_N; atol = 1e-8)
    @printf "  frictionless: islands coincide (leverage equal)        : %s\n" isapprox(per_bank(gk.moments, :leverage, INVESTING), per_bank(gk.moments, :leverage, NONINVESTING); atol = 1e-6)
    @printf "  frictionless: constraint binds to one deposit step     : %s\n" binds_to_one_step(gk, p)
    @printf "  frictional: investing-island V/n above non-investing   : %s\n" fr.ν_I > fr.ν_N
    @printf "  mass conserved in both cases                           : %s\n" isapprox(sum(gk.Λ), 1; atol = 1e-5) && isapprox(sum(fr.Λ), 1; atol = 1e-5)
end

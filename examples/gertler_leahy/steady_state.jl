###########################################################################
# Gertler and Leahy (2008) — the zero-inflation steady state               #
###########################################################################

# One stationary solve at the paper's calibration (its Table 1). The points to check: the
# reset policy is an Ss band around the target, close to the paper's ±ω of its quadratic
# approximation and to the bands it reports for the exact profit; no firm outside the band
# survives to the next period, so only firms hit by a shock adjust; and the frequency of price
# change is near the 0.4 the paper calibrates to. The Phillips-curve slope is the caller's
# aggregation, printed against the Calvo slope at the same frequency.

include("model.jl")

using Printf

"""
Solve the Gertler–Leahy steady state and report the Ss band read off the reset policy, the
frequency of price change, the price index and the Phillips-curve slopes at φ_N ∈ {0, 1}.
"""
function gertler_leahy_steady_state(p = gertler_leahy_params; verbosity = 1)
    firm = gertler_leahy_firm(p)
    (; V, Λ, history, moments) = solve_steady_state_given_env!(firm, gertler_leahy_env(p))

    # The Ss band: the gaps at which the reset keeps the price
    x      = gap_grid(p)
    chosen = policies(firm).gap_chosen
    keep   = chosen .≈ x
    lower, upper = extrema(x[keep])
    target = chosen[1]
    mass_outside = sum(moments.mass_by_gap[.!keep])

    # Frequencies: a shocked firm's gap is uniform over the band, so a headcount keeps with
    # probability band width / φ; the seated moment weights by X^(ε−1)
    h       = step(range(p.x_lo, p.x_hi; length = p.N_x))
    adjust  = 1 - count(keep) * h / p.φ
    freq    = (1 - p.α) * adjust
    ω_quad  = sqrt(2 * (1 - p.α * p.β) * p.b / (p.ε - 1))

    # The caller's Phillips curve, π = λ·(w − p) + β·E π′, against Calvo at θ = 1 − freq
    θ      = 1 - freq
    Ψ      = [1 / (1 + φ_N * p.ε) for φ_N in (0.0, 1.0)]
    λ_ss   = (1 - p.α) * (1 - p.β * p.α) / p.α .* Ψ
    λ_td   = (1 - θ) * (1 - p.β * θ) / θ .* Ψ

    if verbosity > 0
        @printf "Gertler–Leahy steady state (ε = %.0f, α = %.4f, φ = %.3f, b = %.3f, β = %.2f)\n" p.ε p.α p.φ p.b p.β
        @printf "  grid: N_x = %d on [%.3f, %.3f], step %.4f; shock centre c = %.4f\n" p.N_x p.x_lo p.x_hi h shock_center(p)
        @printf "  VFI iters = %d, Λ iters = %d, V finite = %s\n" history.vfi_iters history.lambda_iters all(isfinite, V)
        @printf "  ΣΛ (mass conserved)          = %.10f\n" sum(Λ)
        @printf "  target gap ln Q*             = %+.4f\n" target
        @printf "  band [ln Q_L, ln Q_H]        = [%+.4f, %+.4f]   (quadratic ±ω = ±%.4f)\n" lower upper ω_quad
        @printf "  mass outside the band        = %.2e\n" mass_outside
        @printf "  adjust | shock (headcount)   = %.4f   (paper 0.74)\n" adjust
        @printf "  frequency of price change    = %.4f   (paper 0.40)\n" freq
        @printf "  same, weighted by X^(ε−1)    = %.4f\n" moments.freq_change
        @printf "  price index ∫Q^(1−ε)         = %.6f\n" moments.price_index
        @printf "  mean gap                     = %+.4f\n" moments.mean_gap
        @printf "  Phillips slope λ, φ_N = 0, 1 = %.3f, %.3f   (paper .642, .053)\n" λ_ss...
        @printf "  Calvo slope at θ = %.3f      = %.3f, %.3f   (paper .271, .023)\n" θ λ_td...
    end

    return (; V, Λ, moments, lower, upper, target, mass_outside, adjust, freq, λ_ss, λ_td, history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Gertler–Leahy (2008) steady state…")
    @time gertler_leahy_steady_state()
end

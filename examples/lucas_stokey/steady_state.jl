#######################################################
# Lucas and Stokey (1987) — steady state across inflation #
#######################################################

# The real return and the wage are exogenous, so each inflation rate is one stationary V/Λ solve.
# The driver checks the property the model is known for: inflation taxes the cash good only, so the
# ratio of cash-good to credit-good consumption falls as the nominal rate rises, tracking the
# first-order condition `c₁/c₂ = (α / ((1 − α)(1 + i)))^(1/σ)`. See `model.jl`.

include("model.jl")

using Printf

"The cash-to-credit ratio the intratemporal first-order condition implies at nominal rate `i`."
foc_ratio(p) = (p.α / ((1 - p.α) * (1 + nominal_rate(p))))^(1 / p.σ)

"""
Solve the Lucas–Stokey household at inflation rate `p.π` and report mass, mean bonds, the mean cash
and credit goods, their ratio beside the first-order-condition ratio, and real money demand (equal
to the cash good, the cash constraint binding).
"""
function lucas_stokey_steady_state(p = lucas_stokey_params; verbosity = 1)
    hh = lucas_stokey_household(p)
    (; Λ, moments, history) = solve_steady_state_given_env!(hh, lucas_stokey_env(p))
    (; A, C1, C2) = moments
    ratio = C1 / C2

    if verbosity > 0
        @printf "Lucas–Stokey (π = %.2f, i = %.4f; β = %.2f, σ = %.1f, α = %.2f, r = %.3f)\n" p.π nominal_rate(p) p.β p.σ p.α p.r
        @printf "  VFI iters = %d, Λ iters = %d\n" history.vfi_iters history.lambda_iters
        @printf "  ΣΛ (mass conserved)  = %.8f\n" sum(Λ)
        @printf "  mean bonds A         = %.4f\n" A
        @printf "  cash good C1 (= real money) = %.4f\n" C1
        @printf "  credit good C2       = %.4f\n" C2
        @printf "  C1/C2 = %.4f   (first-order condition: %.4f)\n" ratio foc_ratio(p)
    end
    return (; Λ, A, C1, C2, ratio, history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    πs = [0.0, 0.10, 0.25]
    println("Solving Lucas–Stokey steady states across inflation rates…")
    @time runs = map(πs) do π
        res = lucas_stokey_steady_state(LucasStokeyParams(π = π))
        println()
        res
    end
    ratios = [r.ratio for r in runs]
    @printf "C1/C2 across π = [%s]: [%s]; falling in the nominal rate: %s\n" join((@sprintf("%.2f", π) for π in πs), ", ") join((@sprintf("%.4f", x) for x in ratios), ", ") issorted(ratios; rev = true)
    @printf "Credit good across π: [%s]\n" join((@sprintf("%.4f", r.C2) for r in runs), ", ")
end

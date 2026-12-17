##################################################################
# Cooper–Haltiwanger (2006) — stationary investment distribution  #
##################################################################

# One stationary V/Λ solve over plants at the fixed discount factor and the
# paper's estimates. The shape to verify is Cooper and Haltiwanger's: with all
# three frictions the investment-rate distribution has an inaction mass and a
# spike tail, and disinvestment is rarer than spikes. Each friction is then
# switched off in turn to see what it contributes, and the plant-data moments
# are printed beside them.

include("model.jl")

using Printf

"Solve the stationary distribution and return the investment-rate moments."
function ch_steady_state(p=ch_params)
    (; Λ, moments) = solve_steady_state_given_env!(ch_firm(p), (;))
    return (; moments..., ΣΛ = sum(Λ))
end

"One line of the investment-rate moments."
report(name, s) = @printf "  %-22s mean i/k %.3f, inaction %.3f, spikes %.3f, negative %.3f, mean k %.1f\n" name s.mean_rate s.inaction s.spike s.negative s.mean_k


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Cooper–Haltiwanger (2006) — plant investment under mixed adjustment costs")
    @time s = ch_steady_state(ch_params)
    @printf "  ΣΛ = %.6f\n" s.ΣΛ
    report("all frictions:", s)
    report("no fixed costs:", ch_steady_state(CHParams(F = 0.0, λ = 1.0)))
    report("no convex cost:", ch_steady_state(CHParams(γ = 0.0)))
    report("no resale discount:", ch_steady_state(CHParams(p_s = 1.0)))
    println("  plant data (Cooper–Haltiwanger, LRD): mean i/k 0.122, inaction 0.081, spikes 0.186, negative 0.104")
end

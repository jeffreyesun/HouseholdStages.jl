###########################################################################
# Reis (2006) — inattentive producers, steady state                     #
###########################################################################

# One stationary solve of the producer block. The driver checks that neither belief redraw moves
# mass, reads the inattentiveness at each planning cost off the vintages that carry producers, and
# compares it with the paper's problem solved directly over planning dates and with the paper's
# square-root approximation. It then checks the plan, a price path rising with the drift, the squared
# gap σ²j, and the response of the average price to an innovation in p*.

include("model.jl")

using Printf

"Solve the Reis block: choices under the producer's beliefs, mass under the truth."
function reis_steady_state(p=reis_params; verbosity::Int=1)
    firm = reis_firm(p)
    res  = solve_steady_state_given_env!(firm, (;); vfi_tol=1e-11, lambda_tol=1e-13)
    (; moments) = res
    belief_gap = max(maximum(abs.(moments.pre_belief .- moments.post_belief)),
                     maximum(abs.(moments.pre_guess .- moments.post_guess)))
    @assert belief_gap < 1e-10 "a belief redraw moved mass: $belief_gap"
    verbosity > 0 && @printf("  VFI iters = %d, Λ iters = %d\n", res.history.vfi_iters, res.history.lambda_iters)
    return (; res.V, res.Λ, moments, res.history, belief_gap)
end


# Reading the steady state #
#--------------------------#

"""
What the block's distribution says, by vintage j: the share of producers, the plan's price relative to
p* at the last plan and the mean squared gap; and d, by the cost last seen, the number of vintages
carrying producers who saw it.
"""
function plan_by_vintage(m)
    share = m.mass_by_vintage
    held  = share .> 1e-12
    price = ifelse.(held, m.price_by_vintage ./ max.(share, eps()), NaN)
    gap2  = ifelse.(held, m.gap2_by_vintage ./ max.(share, eps()), NaN)
    d     = vec(count(>(1e-12), m.mass_by_vintage_seen; dims=1))
    return (; share, price, gap2, d)
end

"""
The paper's planning problem solved over planning dates: at a plan that saw cost level k, choose d ≤ J to
maximise Σⱼ₍ⱼ₌₀…d−1₎ βʲ(−σ²j) + βᵈ E[−K + V(K) ∣ k, d quarters of drift]. Returns the d at each level.
"""
function planning_dates(p=reis_params)
    J, Q = p.N_vintage - 1, cost_matrix(p.ε, length(p.K))
    value(d, V, k) = sum(-p.β^j * p.σ^2 * j for j in 0:d-1) + p.β^d * ((Q^d)[:, k]' * (V .- p.K))
    V = zeros(length(p.K))
    for _ in 1:20_000
        V = [maximum(value(d, V, k) for d in 1:J) for k in eachindex(p.K)]
    end
    return [argmax(d -> value(d, V, k), 1:J) for k in eachindex(p.K)]
end

"""
The response of the average price `k` quarters after a unit innovation in p*: the share of producers
that have planned since, vintages j ≤ k, each of which passes the permanent innovation through in full.
"""
price_response(v, k) = sum(v.share[1:min(k, length(v.share) - 1)+1])


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = reis_params
    println("Reis (2006): inattentive producers, p* drifting μ = $(p.μ) a quarter with innovations ±$(p.σ)")
    @time ss = reis_steady_state(p)
    v, d_direct = plan_by_vintage(ss.moments), planning_dates(p)
    @assert maximum(v.d) < p.N_vintage - 1 "inattentiveness reaches the oldest vintage"

    @printf "  ΣΛ (the producers)                      : %.12f\n" sum(ss.Λ)
    @printf "  belief redraws, max |ΔΛ| over cells     : %.2e\n" ss.belief_gap
    @printf "  share planning each quarter             : %.4f\n" ss.moments.planning
    @printf "  mean squared gap, ×1e4                  : %.4f\n" 1e4ss.moments.mean_loss

    println("\n  Inattentiveness by the planning cost last seen")
    println("     K ×1e4   K/σ²    d, block   d, solved directly   √(2K/σ²)")
    for (k, K) in enumerate(p.K)
        @printf "     %5.2f   %5.2f   %d          %d                %.2f\n" 1e4K K / p.σ^2 v.d[k] d_direct[k] sqrt(2K / p.σ^2)
    end

    println("\n  The plan, by vintage j, quarters since the last plan")
    println("     j    share     price − p*_last   (μj)       mean gap², ×1e4  (σ²j)")
    for j in 0:maximum(v.d)-1
        @printf "    %2d   %.4f    %+.4f           (%+.4f)    %.3f            (%.3f)\n" j v.share[j+1] v.price[j+1] p.μ * j 1e4v.gap2[j+1] 1e4p.σ^2 * j
    end

    println("\n  Response k quarters after a unit innovation in p*")
    println("     k    average price")
    for k in 0:maximum(v.d)
        @printf "    %2d   %.3f\n" k price_response(v, k)
    end
end

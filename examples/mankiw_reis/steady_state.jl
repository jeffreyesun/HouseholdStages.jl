###########################################################################
# Mankiw and Reis (2002) — pricing on stale information, steady state   #
###########################################################################

# One stationary solve of the firm block. The driver checks that the belief redraw moves no mass,
# then compares what the block's distribution says against the model's closed forms: the vintage
# shares λ(1 − λ)ʲ, the slope ρʲ of the price on p* at the last update, the squared gap
# var(p*)(1 − ρ²ʲ), and the pass-through of p* now into the price. From the vintage shares and slopes
# it builds the response of the average price to an innovation in p*: the slow diffusion of news.

include("model.jl")

using Printf

"Solve the Mankiw–Reis block: values under the firm's stale belief, mass under the truth."
function mankiw_reis_steady_state(p=mankiw_reis_params; verbosity::Int=1)
    firm = mankiw_reis_firm(p)
    res  = solve_steady_state_given_env!(firm, (;); vfi_tol=1e-10, lambda_tol=1e-13)
    belief_gap = maximum(abs.(res.moments.pre_belief .- res.moments.post_belief))
    @assert belief_gap < 1e-10 "the belief redraw moved mass: $belief_gap"
    verbosity > 0 && @printf("  VFI iters = %d, Λ iters = %d\n", res.history.vfi_iters, res.history.lambda_iters)
    return (; res.V, res.Λ, res.moments, res.history, belief_gap)
end


# Reading the steady state #
#--------------------------#

"""
What the block's distribution says, by vintage j: the share of firms, the slope of the price on p* at
the last update, the mean squared price gap, and the pass-through of p* now into the price.
"""
function pricing_by_vintage(m)
    share = m.mass_by_vintage
    slope = m.p_info_by_vintage ./ m.info2_by_vintage
    gap2  = m.gap2_by_vintage ./ share
    return (; share, slope, gap2, pass_through=m.p_target / m.target2)
end

"""
The model's closed forms at the block's parameters: vintage shares, slopes and squared gaps below the
oldest vintage, and the pass-through λ / (1 − (1 − λ)ρ²) of the model with no oldest vintage.
"""
function closed_forms(p=mankiw_reis_params)
    (; λ, ρ, σ) = p
    j = 0:p.N_vintage-2
    var_x = σ^2 / (1 - ρ^2)
    return (; share=λ .* (1 - λ) .^ j, slope=ρ .^ j, gap2=var_x .* (1 .- ρ .^ (2j)),
              pass_through=λ / (1 - (1 - λ) * ρ^2))
end

"""
The response of the average price `k` quarters after an innovation in p*, per unit of it: a firm of
vintage j ≤ k has seen the innovation, now worth ρ^{k−j} in its p* at the last update, and prices it at
its slope on that. Firms of older vintages have not.
"""
price_response(v, ρ, k) = sum(v.share[j+1] * v.slope[j+1] * ρ^(k - j) for j in 0:k)


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = mankiw_reis_params
    println("Mankiw and Reis (2002): pricing on information updated at rate λ = $(p.λ)")
    @time ss = mankiw_reis_steady_state(p)
    v, c = pricing_by_vintage(ss.moments), closed_forms(p)

    @printf "  ΣΛ (the firms)                          : %.12f\n" sum(ss.Λ)
    @printf "  belief redraw, max |ΔΛ| over cells      : %.2e\n" ss.belief_gap
    @printf "  mean price                              : %+.2e\n" ss.moments.mean_price
    @printf "  pass-through of p* now into the price   : %.4f  (closed form %.4f)\n" v.pass_through c.pass_through
    @printf "  firms at the oldest vintage, %d+         : %.4f  (closed form %.4f)\n" p.N_vintage - 1 v.share[end] (1 - p.λ)^(p.N_vintage - 1)

    println("\n  By vintage j, quarters since the last update")
    println("     j    share   (λ(1−λ)ʲ)    slope on p*ₜ₋ⱼ  (ρʲ)    mean gap², ×1e4  (var(p*)(1−ρ²ʲ))")
    for j in 0:8
        @printf "    %2d   %.4f   (%.4f)      %.4f       (%.4f)    %.3f            (%.3f)\n" j v.share[j+1] c.share[j+1] v.slope[j+1] c.slope[j+1] 1e4v.gap2[j+1] 1e4c.gap2[j+1]
    end

    println("\n  Response k quarters after a unit innovation in p*")
    println("     k    p*      average price   (ρᵏ(1 − (1−λ)^{k+1}))")
    for k in 0:12
        @printf "    %2d   %.3f   %.3f           (%.3f)\n" k p.ρ^k price_response(v, p.ρ, k) p.ρ^k * (1 - (1 - p.λ)^(k + 1))
    end
end

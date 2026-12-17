######################################################################
# Burdett and Mortensen (1998) — steady state                          #
######################################################################
#
# Partial equilibrium given the offer distribution: one stationary V/Λ solve. The properties checked
# are the model's two steady-state identities: unemployment `u = δ(1−λ)/(λ + δ(1−λ))`, and the
# earnings distribution of the employed `G(w) = F(w)/(1 + κ(1 − F(w)))`, which first-order dominates
# the offer distribution because workers climb the ladder.

include("model.jl")

using Printf

"""
Solve the Burdett–Mortensen worker block and compare unemployment and the earnings distribution
with their closed forms.
"""
function burdett_mortensen_steady_state(p = burdett_mortensen_params; verbosity = 1)
    hh  = burdett_mortensen_household(p)
    res = solve_steady_state_given_env!(hh, (;))
    m   = res.moments

    wages, F = offer_grid(p)
    employed_by_wage = m.employed_by_wage
    G_model  = cumsum(employed_by_wage)[2:end] ./ sum(employed_by_wage)
    F_cdf    = cumsum(F)
    κ        = contact_ratio(p)
    G_theory = F_cdf ./ (1 .+ κ .* (1 .- F_cdf))
    u_theory = p.δ * (1 - p.λ) / (p.λ + p.δ * (1 - p.λ))
    gap_G    = maximum(abs.(G_model .- G_theory))
    mean_wage  = m.wage_bill / (1 - m.unemployment)
    mean_offer = sum(wages .* F)
    accepts_up = all(diff(vec(res.V)) .> 0)                 # value rises up the ladder

    if verbosity > 0
        @printf "Burdett–Mortensen ladder (β = %.2f, b = %.2f, p_y = %.2f, δ = %.3f, λ = %.2f, κ = %.2f)\n" p.β p.b p.p_y p.δ p.λ κ
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
        @printf "  ΣΛ                       = %.8f\n" sum(res.Λ)
        @printf "  offer support            = [%.4f, %.4f]\n" first(wages) last(wages)
        @printf "  unemployment             = %.4f   (closed form %.4f)\n" m.unemployment u_theory
        @printf "  mean offer               = %.4f\n" mean_offer
        @printf "  mean wage of employed    = %.4f\n" mean_wage
        @printf "  max |G_model − G_theory| = %.2e\n" gap_G
        @printf "  G below F everywhere     = %s\n" all(G_model .<= F_cdf .+ 1e-12)
        @printf "  value rises with the wage = %s\n" accepts_up
    end
    return (; V = res.V, Λ = res.Λ, m, u_theory, gap_G, mean_wage, mean_offer, accepts_up)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Burdett–Mortensen wage ladder…")
    @time res = burdett_mortensen_steady_state()
    @assert abs(sum(res.Λ) - 1) < 1e-6 "stationary mass leaked"
    @assert abs(res.m.unemployment - res.u_theory) < 1e-5 "unemployment off its closed form"
    @assert res.gap_G < 1e-4 "earnings distribution off its closed form"
end

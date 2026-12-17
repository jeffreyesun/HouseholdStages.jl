##################################################################
# Ehrlich–Becker (1972) — stationary self-protection              #
##################################################################

# Partial equilibrium at a fixed interest rate: one stationary V/Λ solve. The
# points to verify: protection effort rises with the size of the loss and falls
# with wealth, and protection substitutes for precautionary saving: a richer
# household's saving already cushions the loss, and a household that can protect
# itself saves less than one that cannot.

include("model.jl")

using Printf

"Solve the stationary distribution and return protection effort, the loss rate and mean wealth."
function eb_steady_state(p=eb_params)
    hh = eb_household(p)
    (; Λ, moments) = solve_steady_state_given_env!(hh, eb_env(p))
    (; θ, θ_by_wealth, mass_by_wealth, loss_rate, A) = moments
    w_grid = axis_grid(GriddedLayout(:wealth => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log)), :wealth)
    occupied = findall(>(1e-6), mass_by_wealth)
    return (; θ, loss_rate, A, ΣΛ = sum(Λ), w_grid = w_grid[occupied], θ_w = θ_by_wealth[occupied] ./ mass_by_wealth[occupied])
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = eb_params
    println("Ehrlich–Becker (1972) — self-protection against a loss")
    @time s = eb_steady_state(p)
    @printf "  ΣΛ = %.6f, mean wealth = %.3f\n" s.ΣΛ s.A
    @printf "  mean protection θ = %.3f; loss rate %.3f against %.3f unprotected\n" s.θ s.loss_rate p.π0
    @printf "  θ by wealth: %.3f at a = %.2f, %.3f at a = %.2f, %.3f at a = %.2f (falls with wealth: %s)\n" s.θ_w[1] s.w_grid[1] s.θ_w[cld(end, 2)] s.w_grid[cld(end, 2)] s.θ_w[end] s.w_grid[end] issorted(s.θ_w; rev = true)
    s0 = eb_steady_state(EBParams(κ = 1e-6))
    @printf "  precautionary saving: mean wealth %.3f with protection, %.3f without it (loss rate %.3f)\n" s.A s0.A s0.loss_rate
    println("  by loss size:")
    for L in (0.25, 0.5, 0.75)
        sL = eb_steady_state(EBParams(L = L))
        @printf "    L = %.2f: θ = %.3f, loss rate = %.3f, mean wealth = %.3f\n" L sL.θ sL.loss_rate sL.A
    end
end

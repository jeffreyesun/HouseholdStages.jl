####################################################
# Buera–Shin (2013) — partial-equilibrium steady state #
####################################################

# Fixed `w` and `r`: the outer loop is one `solve_steady_state_given_env!` per collateral
# multiple `λ`. The report reads the occupation choice off the start-of-chain value
# `V(a, z, occupation)`: an agent prefers to run a firm where `V(a, z, 2) > V(a, z, 1)`, so the
# smallest such wealth at each ability is the entry threshold. The threshold falls with
# ability, and loosening `λ` lets more of the able-but-poor run firms and narrows the
# capital wedge.

include("model.jl")

using Printf

"Smallest wealth at which running a firm beats working, per ability level (`Inf` where it never does)."
function entry_thresholds(V, layout)
    a_grid = axis_grid(layout, :wealth)
    return map(axes(V, 2)) do iz
        i = findfirst(V[:, iz, 2] .> V[:, iz, 1])
        isnothing(i) ? Inf : a_grid[i]
    end
end

"""
Solve the steady state at collateral multiple `λ` and return the solve, the per-ability
entry thresholds, and the headline moments (entrepreneur-conditional ones normalised by
the entrepreneur share).
"""
function buera_shin_steady_state(p = buera_shin_params; λ = p.λ)
    hh  = buera_shin_household(p)
    env = buera_shin_env(p; λ)
    res = solve_steady_state_given_env!(hh, env)
    m   = res.moments
    layout, _ = buera_shin_layout(p)
    s = m.entre_share
    return (; res.V, res.Λ, res.history, layout,
              thresholds = entry_thresholds(res.V, layout),
              mean_a = m.mean_a, entre_share = s, top_mass = m.top_mass,
              mean_k_ent = m.mean_k / s, frac_constrained = m.constrained / s,
              wedge = m.log_mpk / s - log(env.r + env.δ))
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = buera_shin_params
    println("Solving Buera–Shin occupational choice (partial equilibrium)…")
    @printf "  w = %.2f, r = %.3f, δ = %.2f, λ = %.2f, β = %.3f, ψ = %.3f\n" p.w p.r p.δ p.λ p.β p.ψ
    @time out = buera_shin_steady_state(p)

    @printf "\n  V finite at the choice: %s\n" all(isfinite, max.(out.V[:, :, 1], out.V[:, :, 2]))
    @printf "  mass ΣΛ               : %.8f\n" sum(out.Λ)
    @printf "  mass at top wealth    : %.2e\n" out.top_mass
    @printf "  VFI / Λ iterations    : %d / %d\n" out.history.vfi_iters out.history.lambda_iters
    @printf "  mean wealth           : %.3f\n" out.mean_a
    @printf "  entrepreneur share    : %.3f\n" out.entre_share
    @printf "  mean k per firm       : %.3f\n" out.mean_k_ent
    @printf "  firms at the limit    : %.3f\n" out.frac_constrained
    @printf "  capital wedge         : %.3f   (mean log MPK − log(r+δ) among firms)\n" out.wedge

    println("\nEntry threshold by ability (smallest wealth at which running a firm pays):")
    z_grid = axis_grid(out.layout, :z)
    for (z, t) in zip(z_grid, out.thresholds)
        @printf "  z = %6.3f   a* = %s\n" z (isfinite(t) ? @sprintf("%8.3f", t) : "   never")
    end
    finite = filter(isfinite, out.thresholds)
    @printf "  threshold nonincreasing in z: %s\n" all(diff(finite) .<= 1e-9)

    println("\nFinancial reform — loosening the collateral multiple λ:")
    i4, i5 = length(z_grid) - 5, length(z_grid) - 4
    @printf "  %6s %10s %10s %10s %12s %12s\n" "λ" "ent share" "at limit" "wedge" @sprintf("a*(z=%.2f)", z_grid[i4]) @sprintf("a*(z=%.2f)", z_grid[i5])
    for λ in (1.0, 1.5, 3.0, 10.0)
        r = buera_shin_steady_state(p; λ)
        @printf "  %6.1f %10.3f %10.3f %10.3f %12.3f %12.3f\n" λ r.entre_share r.frac_constrained r.wedge r.thresholds[i4] r.thresholds[i5]
    end
end

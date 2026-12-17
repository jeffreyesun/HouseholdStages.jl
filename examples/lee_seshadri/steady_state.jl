######################################################################
# Lee and Seshadri (2019) — stationary dynasty                         #
######################################################################
#
# Partial equilibrium (the wage is fixed): one stationary V/Λ solve of the generational block. The
# properties checked are the paper's: richer parents invest more in every childhood stage, and the
# investment channel alone (newborn skill is drawn independently of the parent) produces a positive
# intergenerational elasticity of human capital below one.

include("model.jl")

using Printf

"""
Intergenerational elasticity: the mass-weighted OLS slope of the grown child's log skill on the
parent's log skill, from the joint distribution `joint[hp, hc]` at the end of childhood.
"""
function intergenerational_elasticity(joint, grid)
    x, y = log.(grid), log.(grid)
    wx, wy = vec(sum(joint; dims = 2)), vec(sum(joint; dims = 1))
    mx, my = sum(wx .* x) / sum(wx), sum(wy .* y) / sum(wy)
    cov = sum(joint .* ((x .- mx) * (y .- my)')) / sum(joint)
    var = sum(wx .* (x .- mx) .^ 2) / sum(wx)
    return cov / var
end

"""
Solve the Lee–Seshadri dynasty and report mass, mean parental skill, spending by stage and by
parental skill tercile, and the intergenerational elasticity.
"""
function lee_seshadri_steady_state(p = lee_seshadri_params; verbosity = 1)
    hh   = lee_seshadri_household(p)
    res  = solve_steady_state_given_env!(hh, (;))
    m    = res.moments
    grid = skill_grid(p)
    J    = n_stages(p)

    parents  = vec(m.parents)
    spend    = [vec(m[Symbol(:spend_, j)]) for j in 1:J]
    per_hp   = [s ./ max.(parents, eps()) for s in spend]                 # mean spending at each hp
    occupied = parents .> 1e-6
    mean_spend = [sum(s) / sum(parents) for s in spend]
    rising   = all(issorted(s[occupied]) for s in per_hp)
    ige      = intergenerational_elasticity(m.joint, grid)

    # Terciles of the parental skill distribution, for a readable spending table.
    cdf = cumsum(parents) ./ sum(parents)
    terc = [cdf .<= 1/3, 1/3 .< cdf .<= 2/3, cdf .> 2/3]
    by_terc = [[sum(s[t]) / max(sum(parents[t]), eps()) for t in terc] for s in spend]

    if verbosity > 0
        @printf "Lee–Seshadri dynasty (J = %d stages, β = %.2f, α = %.2f, w = %.2f)\n" J p.β p.α p.w
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
        @printf "  V finite everywhere = %s\n" all(isfinite, res.V)
        @printf "  ΣΛ                  = %.8f\n" sum(res.Λ)
        @printf "  mean parental skill = %.4f\n" m.mean_hp
        @printf "  mean spending by stage = [%s]\n" join((@sprintf("%.4f", s) for s in mean_spend), ", ")
        println("  spending by parental-skill tercile (low, mid, high):")
        for j in 1:J
            @printf "    stage %d: [%s]\n" j join((@sprintf("%.4f", s) for s in by_terc[j]), ", ")
        end
        @printf "  spending rises with parental skill in every stage = %s\n" rising
        @printf "  intergenerational elasticity of skill = %.4f\n" ige
    end
    return (; V = res.V, Λ = res.Λ, m, mean_spend, by_terc, rising, ige)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Lee–Seshadri dynasty…")
    @time res = lee_seshadri_steady_state()
    @assert abs(sum(res.Λ) - 1) < 1e-6 "stationary mass leaked"
    @assert res.rising "spending does not rise with parental skill"
    @assert 0 < res.ige < 1 "intergenerational elasticity outside (0, 1)"
end

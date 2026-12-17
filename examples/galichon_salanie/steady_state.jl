###########################################################################
# Galichon and Salanié (2022) — the matching equilibrium with transfers     #
###########################################################################

# The equilibrium splits each couple's surplus Φ into U for the man and Φ − U for the woman
# so that the men of type x who demand a type-y wife are exactly the women of type y who
# demand a type-x husband. Each side's demand is its block solved at its utilities. The
# excess demand log μᵐ − log μʷ is the gradient of the paper's dual of the social surplus,
# Σₓ nₓ Gₓ(U) + Σ_y m_y H_y(Φ − U), so the driver descends it, moving each pair's U by its log
# excess demand over 1/σ_m + 1/σ_w: the rate at which that log excess moves in U when the pair's
# share of each side is small. Each side's value is the same in every cell, since a fresh type
# is drawn first, and is that side's term of the dual.

include("model.jl")

using Printf


# One side's demand #
#-------------------#

"""
Solve one side's block at its utilities `U`, own type by partner type, and scale its
distribution by the side's mass: the matches it demands, its singles, and Σ masses·G(U), its
term in the dual of the social surplus.
"""
function side_demand(hh, U, masses)
    (; V, Λ) = solve_steady_state_given_env!(hh, (; U))
    μ = sum(masses) .* Λ
    return (; matched=μ[:, 2:end], single=μ[:, 1], dual=sum(masses) * V[1], Λ)
end


# Equilibrium #
#-------------#

"""
The matching equilibrium at `p`: the men's utilities `U` at which both sides demand
the same matches `μ`, with each side's singles, its stationary distribution and the social surplus.
"""
function market_equilibrium(p = gs_params; tol=1e-10, maxiter=200)
    men, women = galichon_salanie_household(p; side=:men), galichon_salanie_household(p; side=:women)
    Φ = joint_surplus(p)
    U = Φ ./ 2
    iters = 0
    while true
        dm = side_demand(men, U, p.n)
        dw = side_demand(women, permutedims(Φ .- U), p.m)
        excess = log.(dm.matched) .- log.(permutedims(dw.matched))
        if maximum(abs, excess) < tol
            return (; U, μ=dm.matched, μ_x0=dm.single, μ_0y=dw.single, Λ_m=dm.Λ, Λ_w=dw.Λ,
                      dual=dm.dual + dw.dual, iters)
        end
        U = U .- excess ./ (1 / p.σ_m + 1 / p.σ_w)
        iters += 1
        @assert iters <= maxiter
    end
end


# Checks against the paper #
#--------------------------#

"""
The social surplus from the matching, Σ μΦ less each side's entropy of choice; at
equilibrium it equals the dual the blocks' values sum to.
"""
function primal_surplus(eq, p = gs_params)
    (; μ, μ_x0, μ_0y) = eq
    choice_entropy(μ_own, μ_single, masses) = sum(@. μ_own * log(μ_own / masses)) + sum(@. μ_single * log(μ_single / masses))
    return sum(μ .* joint_surplus(p)) - p.σ_m * choice_entropy(μ, μ_x0, p.n) - p.σ_w * choice_entropy(μ', μ_0y, p.m)
end

"""
The largest gap in the Choo–Siow identity (σ_m + σ_w)·log μ_xy = Φ_xy + σ_m·log μ_x0 +
σ_w·log μ_0y, which the equilibrium matching satisfies exactly.
"""
function choo_siow_gap(eq, p = gs_params)
    (; μ, μ_x0, μ_0y) = eq
    Φ, μ_0y = joint_surplus(p), permutedims(μ_0y)
    return maximum(abs, @. (p.σ_m + p.σ_w) * log(μ) - Φ - p.σ_m * log(μ_x0) - p.σ_w * log(μ_0y))
end

"The share of couples whose partners are of the same type."
same_type_share(μ) = sum(μ[i, i] for i in 1:minimum(size(μ))) / sum(μ)


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = gs_params
    println("Galichon–Salanié matching equilibrium, three types a side, λ = $(p.λ)…")
    @time eq = market_equilibrium(p)

    @printf "  equilibrium in %d steps; ΣΛ men = %.6f, ΣΛ women = %.6f\n" eq.iters sum(eq.Λ_m) sum(eq.Λ_w)
    @printf "  men's mass by type:   %s  (given %s)\n" round.(eq.μ_x0 .+ vec(sum(eq.μ; dims=2)); digits=6) p.n
    @printf "  women's mass by type: %s  (given %s)\n" round.(eq.μ_0y .+ vec(sum(eq.μ; dims=1)); digits=6) p.m
    @printf "  Choo–Siow identity gap = %.2e; social surplus primal = %.6f, dual = %.6f\n" choo_siow_gap(eq, p) primal_surplus(eq, p) eq.dual
    println("  matches μ[x, y] (rows men, columns women), then singles:")
    for x in axes(eq.μ, 1)
        @printf "    x = %d   %s   single %.4f\n" x join((@sprintf("%.4f", v) for v in eq.μ[x, :]), "  ") eq.μ_x0[x]
    end
    @printf "    single  %s\n" join((@sprintf("%.4f", v) for v in eq.μ_0y), "  ")
    println("  the man's systematic utility U[x, y] of each match:")
    for x in axes(eq.U, 1)
        @printf "    x = %d   %s\n" x join((@sprintf("%+.4f", v) for v in eq.U[x, :]), "  ")
    end

    println("  complementarity λ   same-type share   singles share")
    for λ in (0.0, 0.5, 1.0, 2.0)
        pλ = GalichonSalanieParams(; λ)
        r  = market_equilibrium(pλ)
        @printf "    %5.2f   %15.4f   %13.4f\n" λ same_type_share(r.μ) (sum(r.μ_x0) + sum(r.μ_0y)) / (sum(p.n) + sum(p.m))
    end
end

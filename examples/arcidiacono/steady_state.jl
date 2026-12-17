###########################################################################
# Arcidiacono (2004) — one cohort's college career and its ability sorting #
###########################################################################

# The block's steady state is one cohort: value iteration settles at once, since the cohort leaves
# after its second period, and the distribution leaving the block is the cohort's whole history —
# its ability, its first and second options, the grade signal it saw and its true learned ability.
# Every table below sums that distribution. The posterior redraw is checked to move no mass.

include("model.jl")

using Printf

"Solve the Arcidiacono block: values under beliefs, the cohort's history under the truth."
function arcidiacono_steady_state(p = arcidiacono_params; verbosity::Int = 1)
    hh  = arcidiacono_household(p)
    res = solve_steady_state_given_env!(hh, (;))
    verbosity > 0 && @printf("  VFI iters = %d, Λ iters = %d\n", res.history.vfi_iters, res.history.lambda_iters)
    return (; res.V, res.Λ, res.moments, res.history,
              belief_gap = maximum(abs.(res.moments.pre_belief .- res.moments.post_belief)))
end


# Reading the cohort's history #
#------------------------------#

"The major of each option, 0 for work."
major_index(p = arcidiacono_params) = [o == :work ? 0 : school(o, p).k for o in options(p)]

"""
The cohort's history flattened to the quantities the tables read: mass, ability, signal, true learned
ability η₁ + η₂ and the two periods' majors (0 for work), one entry per cell.
"""
function history(Λ, p = arcidiacono_params)
    ℓ, k = learning(p), major_index(p)
    grid = Iterators.product(p.A, ℓ.η1, ℓ.η2, ℓ.s, 1:2, k, k)
    return (; mass = vec(Λ),
              A  = vec([g[1] for g in grid]), u = vec([g[2] + g[3] for g in grid]),
              s  = vec([g[4] for g in grid]),
              k1 = vec([g[6] for g in grid]), k2 = vec([g[7] for g in grid]))
end

"The mass-weighted mean of `x` over the cells where `sel` holds."
mean_over(h, x, sel) = sum(h.mass .* x .* sel) / sum(h.mass .* sel)

"The mass where `sel` holds."
mass_over(h, sel) = sum(h.mass .* sel)

"""
The population's own regression of true learned ability on the signal among first-period students:
the slope for stayers' η₁ + η₂ and for the transferable η₁ alone, the paper's signal-to-noise ratios.
"""
function population_snr(Λ, p = arcidiacono_params)
    ℓ = learning(p)
    students = Λ[:, :, :, :, :, 2:end, :]
    w  = vec(sum(students; dims = (1, 5, 6, 7)))
    η1 = vec([x for x in ℓ.η1, _ in ℓ.η2, _ in ℓ.s])
    η2 = vec([y for _ in ℓ.η1, y in ℓ.η2, _ in ℓ.s])
    s  = vec([z for _ in ℓ.η1, _ in ℓ.η2, z in ℓ.s])
    w ./= sum(w)
    slope(y) = sum(w .* y .* s) / sum(w .* s .^ 2)
    return (; stay = slope(η1 .+ η2), switch = slope(η1))
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = arcidiacono_params
    println("Arcidiacono (2004): college and major choice with learning from grades")
    @time ss = arcidiacono_steady_state(p)
    h = history(ss.Λ, p)
    names = ["Natural science", "Business", "Soc sci/hum", "Education"]
    snr = population_snr(ss.Λ, p)

    @printf "  ΣΛ (the cohort)                       : %.12f\n" sum(ss.Λ)
    @printf "  posterior redraw, max |ΔΛ| over cells  : %.2e\n" ss.belief_gap
    @printf "  signal-to-noise, stay / switch         : %.3f / %.3f  (paper: %.2f / %.2f)\n" snr.stay snr.switch p.snr_stay p.snr_switch
    @printf "  attend college in period 1 / 2         : %.3f / %.3f\n" mass_over(h, h.k1 .> 0) mass_over(h, h.k2 .> 0)

    println("\n  Mean SAT math by major (the paper's Table 11)")
    println("                      share 1   SAT 1   share 2   SAT 2")
    for k in 1:4
        @printf "    %-16s   %6.3f   %5.0f    %6.3f   %5.0f\n" names[k] mass_over(h, h.k1 .== k) 100mean_over(h, h.A, h.k1 .== k) mass_over(h, h.k2 .== k) 100mean_over(h, h.A, h.k2 .== k)
    end
    @printf "    %-16s   %6.3f   %5.0f    %6.3f   %5.0f\n" "No college" mass_over(h, h.k1 .== 0) 100mean_over(h, h.A, h.k1 .== 0) mass_over(h, h.k2 .== 0) 100mean_over(h, h.A, h.k2 .== 0)

    println("\n  Where each first-period major goes (the paper's Table 12), % of the major")
    println("                        NS     Bus    Soc    Edu    Drop")
    for k in 1:4
        from = h.k1 .== k
        shares = [mass_over(h, from .& (h.k2 .== d)) for d in (1, 2, 3, 4, 0)] ./ mass_over(h, from)
        @printf "    %-16s %s\n" names[k] join((@sprintf("%5.1f%%", 100x) for x in shares), " ")
    end

    println("\n  First-period students by what they did next (the paper's Table 4)")
    println("                 share   mean grade surprise s   mean true learned ability η₁+η₂")
    student = h.k1 .> 0
    for (label, sel) in (("stay", student .& (h.k2 .== h.k1)),
                         ("switch", student .& (h.k2 .> 0) .& (h.k2 .!= h.k1)),
                         ("drop out", student .& (h.k2 .== 0)))
        @printf "    %-10s  %6.3f        %+.3f                    %+.3f\n" label mass_over(h, sel) / mass_over(h, student) mean_over(h, h.s, sel) mean_over(h, h.u, sel)
    end
end

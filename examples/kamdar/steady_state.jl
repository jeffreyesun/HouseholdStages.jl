###########################################################################
# Kamdar (2019) — the inattentive consumer's signal and its beliefs       #
###########################################################################

# The consumer chooses its signal once, as the paper's does: the weight h on the price level and the
# noise variance σ²_ε that minimise the expected squared labor error plus λ times the bits the signal
# carries. Each candidate signal is one stationary solve of the block, whose distribution gives the
# expected error; the search is golden section on each of log σ²_ε and h in turn. The same search on
# the steady-state Kalman filter's closed form is the benchmark. At the chosen signal the driver
# compares the block's distribution with the closed forms: the truth's variances, the beliefs'
# covariance, and the slopes of beliefs on the truth. Then it repeats the choice at other costs λ.

include("model.jl")

using Printf

"Solve the Kamdar block at the signal in `p`: labor under beliefs, mass under the truth."
function kamdar_steady_state(p=kamdar_params; verbosity::Int=1)
    res = solve_steady_state_given_env!(kamdar_household(p), (;); vfi_tol=1e-10, lambda_tol=1e-12)
    verbosity > 0 && @printf("  VFI iters = %d, Λ iters = %d\n", res.history.vfi_iters, res.history.lambda_iters)
    return (; res.V, res.Λ, res.moments, res.history, objective=res.moments.labor_gap2 + p.λ * kalman(p).bits)
end


# Choosing the signal #
#---------------------#

"`p` with the fields in `kw` replaced."
with(p::KamdarParams; kw...) = KamdarParams(; (k => getfield(p, k) for k in fieldnames(KamdarParams))..., kw...)

"The minimiser of `f` on `[a, b]` by golden-section search, to an interval of width `tol`."
function golden(f, a, b; tol)
    r = (√5 - 1) / 2
    c, d = b - r * (b - a), a + r * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol
        if fc < fd
            b, d, fd = d, c, fc
            c = b - r * (b - a)
            fc = f(c)
        else
            a, c, fc = c, d, fd
            d = a + r * (b - a)
            fd = f(d)
        end
    end
    return (a + b) / 2
end

"The objective at the signal in `p` from the block: its expected squared labor error plus λ times the bits."
block_objective(p) = kamdar_steady_state(p; verbosity=0).objective

"The same objective in closed form: the posterior variance of l*, ω²·1'Σ1, plus λ times the bits."
closed_objective(p) = (f = kalman(p); p.ω^2 * sum(f.Σ) + p.λ * f.bits)

"""
The signal minimising `objective`, by golden section on log σ²_ε and then on h, `rounds` times over,
starting from the signal in `p`.
"""
function choose_signal(objective, p; rounds=2)
    for _ in 1:rounds
        p = with(p; σ2ε=exp(golden(x -> objective(with(p; σ2ε=exp(x))), log(0.2), log(20.0); tol=0.04)))
        p = with(p; h=golden(h -> objective(with(p; h)), 0.8, 1.3; tol=0.01))
    end
    return p
end


# Reading the steady state #
#--------------------------#

"""
What the block's distribution says: the truth's variances and correlation, the beliefs' variances and
correlation, and the slopes of each belief on each fundamental.
"""
function beliefs_and_truth(m)
    corr(xy, xx, yy) = xy / sqrt(xx * yy)
    return (; var_θ=m.θθ, var_p=m.pp, corr_truth=corr(m.θp, m.θθ, m.pp),
              var_θ̂=m.θ̂θ̂, var_p̂=m.p̂p̂, corr_beliefs=corr(m.θ̂p̂, m.θ̂θ̂, m.p̂p̂),
              slopes=[m.θ̂θ/m.θθ m.θ̂p/m.pp; m.p̂θ/m.θθ m.p̂p/m.pp])
end

"""
The same in closed form. The posterior mean x̂ has variance C = Γ − Σ, and since the truth is x̂ plus
an error orthogonal to it, its covariance with the truth is C as well.
"""
function closed_forms(p)
    (; Γ) = fundamentals(p)
    C = Γ - kalman(p).Σ
    return (; var_θ=Γ[1, 1], var_p=Γ[2, 2], corr_truth=0.0, var_θ̂=C[1, 1], var_p̂=C[2, 2],
              corr_beliefs=C[1, 2] / sqrt(C[1, 1] * C[2, 2]), slopes=C ./ diag(Γ)')
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = kamdar_params
    println("Kamdar (2019): the inattentive consumer, λ = $(p.λ) a bit")
    @time chosen = choose_signal(block_objective, p)
    bench = choose_signal(closed_objective, p)
    ss = kamdar_steady_state(chosen)
    v, c = beliefs_and_truth(ss.moments), closed_forms(chosen)

    @printf "  ΣΛ (the consumers)                        : %.12f\n" sum(ss.Λ)
    @printf "  signal weight on p, h                     : %.3f   (closed form %.3f)\n" chosen.h bench.h
    @printf "  signal noise variance σ²_ε                : %.3f   (closed form %.3f)\n" chosen.σ2ε bench.σ2ε
    @printf "  bits a quarter                            : %.4f  (closed form %.4f)\n" kalman(chosen).bits kalman(bench).bits
    @printf "  expected squared labor error              : %.4f  (ω²·1'Σ1 %.4f)\n" ss.moments.labor_gap2 chosen.ω^2 * sum(kalman(chosen).Σ)
    @printf "  mean beliefs θ̂, p̂                          : %+.1e, %+.1e\n" ss.moments.mean_θ̂ ss.moments.mean_p̂

    println("\n  The truth and the beliefs                  block      closed form")
    @printf "    var θ                                   %.4f     %.4f\n" v.var_θ c.var_θ
    @printf "    var p                                   %.4f     %.4f\n" v.var_p c.var_p
    @printf "    corr(θ, p)                              %+.4f    %+.4f\n" v.corr_truth c.corr_truth
    @printf "    var θ̂                                   %.4f     %.4f\n" v.var_θ̂ c.var_θ̂
    @printf "    var p̂                                   %.4f     %.4f\n" v.var_p̂ c.var_p̂
    @printf "    corr(θ̂, p̂)                              %+.4f    %+.4f\n" v.corr_beliefs c.corr_beliefs
    for (i, b) in enumerate(("θ̂", "p̂")), (j, x) in enumerate(("θ", "p"))
        @printf "    slope of %s on %s                         %.4f     %.4f\n" b x v.slopes[i, j] c.slopes[i, j]
    end

    println("\n  By the cost of a bit λ, each signal chosen on the block (closed form in parentheses)")
    println("     λ     σ²_ε             h               bits             corr(θ̂, p̂)       slope of θ̂ on p")
    for λ in (0.5, 1.0, 2.0)
        q = λ == p.λ ? chosen : choose_signal(block_objective, with(chosen; λ); rounds=1)
        b = choose_signal(closed_objective, with(chosen; λ))
        vq, cq = beliefs_and_truth(kamdar_steady_state(q; verbosity=0).moments), closed_forms(b)
        @printf "    %.1f   %.3f (%.3f)    %.3f (%.3f)    %.3f (%.3f)    %.3f (%.3f)    %.3f (%.3f)\n" λ q.σ2ε b.σ2ε q.h b.h kalman(q).bits kalman(b).bits vq.corr_beliefs cq.corr_beliefs vq.slopes[1, 2] cq.slopes[1, 2]
    end
end

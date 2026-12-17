###########################################################################
# Maćkowiak–Wiederholt (2009) — the allocation of attention and the price #
# level in the white-noise case                                           #
###########################################################################

# Two loops close the block. The inner one prices attention: it finds the shadow price μ of a bit
# at which the two signals use exactly κ bits. The outer one is the paper's equilibrium: firms'
# prices respond to Δ by 1 − 2^(−2κ₁), so the price level is p = (1 − 2^(−2κ₁))·(ζ + α·(1 − ζ))·q,
# and ζ is the fixed point of that map. The checks are the paper's closed forms: the allocation
# (36), the equal posterior variances it implies and the equilibrium price level (38).

include("model.jl")

using Printf

"The parameters with some fields changed."
with_params(p; kw...) = MW2009Params(; (f => getfield(p, f) for f in fieldnames(MW2009Params))..., kw...)

"""
The root of `f` on `[a, b]` by the Illinois variant of false position; `f(a)` and `f(b)` do not share
a sign.
"""
function illinois(f, a, b; tol=1e-10, maxiter=100)
    fa, fb = f(a), f(b)
    fa == 0 && return a
    fb == 0 && return b
    @assert sign(fa) != sign(fb)

    side = 0
    for _ in 1:maxiter
        c  = (a * fb - b * fa) / (fb - fa)
        fc = f(c)
        (abs(fc) < tol || abs(b - a) < tol) && return c
        if sign(fc) == sign(fb)
            b, fb = c, fc
            side == -1 && (fa /= 2)
            side = -1
        else
            a, fa = c, fc
            side == 1 && (fb /= 2)
            side = 1
        end
    end
    @assert false
end


# The paper's closed forms #
#--------------------------#

"The paper's (36): the bits on aggregate conditions, `κ/2 + ¼·log₂(σ_Δ²/σ_z²)` clamped to `[0, κ]`."
closed_form_bits_agg(σ_agg, p = mw2009_params) = clamp(p.κ / 2 + log2(σ_agg^2 / p.σ_z^2) / 4, 0, p.κ)

"The paper's (38) between its corners: the price level's response `ζ = 1 − 2^(−κ)·σ_z/(α·σ_q)`, clamped to `[0, 1]`."
closed_form_ζ(p = mw2009_params) = clamp(1 - 2.0^(-p.κ) * p.σ_z / (p.α * p.σ_q), 0, 1)


# Pricing attention #
#-------------------#

"""
The firm's allocation of attention at the price level `p = ζ·q`: the shadow price `μ` of a bit at
which the two signals use `κ` bits between them, found on `log μ`. Above `B·ln 2·σ_z²` neither signal
is worth a bit. Returns `μ`, the bits on each signal and the stationary `(V, Λ)`.
"""
function allocate_attention(p, ζ; V_init=nothing)
    firm = mw2009_firm(p; ζ)
    solve(logμ) = solve_steady_state_given_env!(firm, (; μ=exp(logμ)); V_init)
    excess(logμ) = (m = solve(logμ).moments; m.bits_agg + m.bits_idio - p.κ)

    logμ_free = log(p.B * log(2) * p.σ_z^2)
    logμ = illinois(excess, logμ_free - p.κ * log(2) - 15, logμ_free + 1; tol=1e-9)
    (; V, Λ, moments) = solve(logμ)
    return (; μ=exp(logμ), moments.bits_agg, moments.bits_idio, V, Λ, firm)
end


# Equilibrium price level #
#-------------------------#

"""
The white-noise equilibrium: the price level's response `ζ` to nominal demand at which firms,
allocating attention against `σ_Δ(ζ)`, set prices whose average responds by `ζ`. Returns `ζ`, the
allocation at it and the stationary `(V, Λ)` over the two pricing errors.
"""
function mw2009_equilibrium(p = mw2009_params; verbosity=1)
    V = nothing
    function implied_ζ(ζ)
        (; bits_agg, V) = allocate_attention(p, ζ; V_init=V)
        return (1 - 2.0^(-2bits_agg)) * (ζ + p.α * (1 - ζ))
    end
    ζ = illinois(ζ -> implied_ζ(ζ) - ζ, 0.0, 1.0; tol=1e-9)
    (; μ, bits_agg, bits_idio, V, Λ, firm) = allocate_attention(p, ζ; V_init=V)

    if verbosity >= 1
        e_agg, e_idio = axis_grid(start_layout(firm), :agg_error), axis_grid(start_layout(firm), :idio_error)
        sd_agg  = sqrt(sum(Λ .* e_agg .^ 2))
        sd_idio = sqrt(sum(Λ .* e_idio' .^ 2))
        σ_agg   = σ_Δ(ζ, p)
        @printf "Maćkowiak–Wiederholt white-noise equilibrium (κ = %.1f bits, α = %.2f, σ_z/σ_q = %.0f)\n" p.κ p.α p.σ_z / p.σ_q
        @printf "  ΣΛ (total mass)                          : %.10f\n" sum(Λ)
        @printf "  mean pricing error, aggregate / idio     : %+.2e / %+.2e\n" sum(Λ .* e_agg) sum(Λ .* e_idio')
        @printf "  shadow price of a bit: block / B·ln2·θ²  : %.4e / %.4e\n" μ p.B * log(2) * σ_agg * p.σ_z * 2.0^(-p.κ)
        @printf "  bits on aggregate: block / (36)          : %.6f / %.6f\n" bits_agg closed_form_bits_agg(σ_agg, p)
        @printf "  bits on idiosyncratic                    : %.6f  (%.1f%% of attention)\n" bits_idio 100bits_idio / p.κ
        @printf "  posterior sd from Λ, aggregate / idio    : %.6f / %.6f  (equal under (36))\n" sd_agg sd_idio
        @printf "  price response to Δ / to z               : %.4f / %.4f\n" 1 - 2.0^(-2bits_agg) 1 - 2.0^(-2bits_idio)
        @printf "  price level response ζ: block / (38)     : %.6f / %.6f  (1 under perfect information)\n" ζ closed_form_ζ(p)
    end
    return (; ζ, μ, bits_agg, bits_idio, V, Λ)
end

"""
The equilibrium across information flows κ and degrees of real rigidity α: the attention on aggregate
conditions and the price level's response to nominal demand, the block's against (38).
"""
function attention_table(p = mw2009_params; κs=(3.0, 7.0, 8.0), αs=(0.15, 1.0), verbosity=1)
    rows = []
    for α in αs, κ in κs
        pk = with_params(p; α, κ)
        (; ζ, bits_agg) = mw2009_equilibrium(pk; verbosity=0)
        push!(rows, (; α, κ, bits_agg, share=bits_agg / κ, ζ, ζ_closed=closed_form_ζ(pk)))
    end

    if verbosity >= 1
        println("\n  α      κ     bits on Δ   share    ζ block    ζ (38)     |gap|")
        for r in rows
            @printf "  %.2f  %4.1f   %8.5f   %5.1f%%   %8.5f   %8.5f   %.1e\n" r.α r.κ r.bits_agg 100r.share r.ζ r.ζ_closed abs(r.ζ - r.ζ_closed)
        end
    end
    return rows
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Maćkowiak–Wiederholt white-noise equilibrium…")
    @time mw2009_equilibrium()
    @time attention_table()
end

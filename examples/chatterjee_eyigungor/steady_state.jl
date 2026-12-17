##########################################################################
# Chatterjee and Eyigungor — long-term bond price fixed point ⇄ sovereign #
##########################################################################

# The price `q(b', y)` of a long-term bond depends on next period's default policy and, through the
# resale value of the non-maturing stock, on next period's issuance policy and price. The outer loop
# is a damped fixed point on the schedule: solve the block at `q`, read the default probability off
# the block's by-moments and the issuance policy by pushing unit masses through the named issuance
# stage, reprice, damp, repeat.

include("model.jl")

using Printf


# Policies and repricing #
#------------------------#

"The issuance `[b', y]` of a good-standing mass `Λ_good[b, y]`, pushed through the solved issuance stage."
function issued(built, Λ_good)
    stage = built.issue
    Λ     = zeros(layout_size(start_layout(stage)))
    Λ[:, :, 1] .= Λ_good
    return copy(forward!(stage, Λ)[:, :, 1])
end

"The issuance `[b', y]` of a unit mass at debt node `ib`, at every endowment."
function issued_from(built, ib)
    Λ_good = zeros(length(built.bgrid), length(built.y_grid))
    Λ_good[ib, :] .= 1.0
    return issued(built, Λ_good)
end

"`Q[b, y]`: the price at the debt a good-standing sovereign at `(b, y)` issues to."
function issuance_price(built, q)
    Q = similar(q)
    for ib in eachindex(built.bgrid)
        Q[ib, :] .= vec(sum(issued_from(built, ib) .* q; dims = 1))
    end
    return Q
end

"`D[b, y]`: the share of a good-standing sovereign at `(b, y)` that defaults, from the block's by-moments."
function default_probability(m)
    return m.default_mass ./ m.good_mass
end

"The lenders' break-even schedule `q[b', y]`."
function reprice(built, D, q, p)
    Q = issuance_price(built, q)
    payoff = (1 .- D) .* (p.λ .+ (1 - p.λ) .* (p.κ .+ Q))      # per (b', y')
    return payoff * built.P_y' ./ (1 + p.rf)                     # E over y' given y
end


# Outer fixed point #
#-------------------#

"Solve the sovereign block by a damped fixed point on the bond-price schedule."
function ce_steady_state(p = ce_params; update_speed = 0.6, tol = 1e-4, max_iter = 300)
    built = ce_household(p)
    q_rf  = (p.λ + (1 - p.λ) * p.κ) / (p.λ + p.rf)              # risk-free price of the bond
    q     = fill(q_rf, p.N_b, p.N_y)
    res, err, iters = nothing, Inf, 0
    while iters < max_iter
        res = isnothing(res) ? solve_steady_state_given_env!(built.hh, ce_env(q)) :
              solve_steady_state_given_env!(built.hh, ce_env(q); V_init = res.V, Λ_init = res.Λ)
        q_new = reprice(built, default_probability(res.moments), q, p)
        err   = maximum(abs.(q_new .- q))
        iters += 1
        err <= tol && break
        q .+= update_speed .* (q_new .- q)
    end
    err <= tol || @warn "CE q fixed point stopped at q_err = $err after $iters iterations."
    return (; res, q, q_rf, built, p, iters, err)
end

"The annualised spread of the bond priced at `q`, in basis points: yield `(λ + (1−λ)κ)/q − λ` against `rf`."
function spread_bps(q, p)
    q > 1e-8 || return Inf
    r_b = (p.λ + (1 - p.λ) * p.κ) / q - p.λ
    return ((1 + r_b)^4 - (1 + p.rf)^4) * 1e4
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving Chatterjee–Eyigungor long-term sovereign debt…")
    @time sol = ce_steady_state()
    (; res, q, built, p) = sol
    m = res.moments
    @printf "q fixed point: %d iterations, q_err = %.1e\n" sol.iters sol.err
    @printf "  ΣΛ                     = %.6f\n" sum(res.Λ)
    @printf "  debt / annual output   = %.3f\n" m.mean_debt / (4 * m.mean_y)
    @printf "  default rate (annual)  = %.4f   of sovereigns in good standing\n" 1 - (1 - m.default_rate / (1 - m.excluded))^4
    @printf "  excluded share         = %.4f\n" m.excluded
    @printf "  mass at the debt cap   = %.1e\n" m.debt_cap

    mean_spread = m.issue_spread / m.issue_mass
    @printf "  mean spread (bps)      = %.1f   at the stock issued to\n" mean_spread

    println("\n  Spread (bps) by debt b' and endowment y:")
    iys = (2, cld(p.N_y, 2), p.N_y - 1)
    @printf "    %6s %s\n" "b'" join([@sprintf("%9s", @sprintf("y=%.3f", built.y_grid[i])) for i in iys])
    for b in (0.2, 0.4, 0.6, 0.8, 1.0)
        ib = argmin(abs.(built.bgrid .- b))
        @printf "    %6.2f %s\n" built.bgrid[ib] join([@sprintf("%9.0f", min(spread_bps(q[ib, i], p), 99999)) for i in iys])
    end
    falling_in_debt = all(issorted(q[:, i]; rev = true) for i in 1:p.N_y)
    rising_in_y     = all(issorted(q[ib, 2:end]) for ib in 1:p.N_b)
    @printf "\n  price falls with debt: %s; rises with the endowment above its lowest state: %s\n" falling_in_debt rising_in_y
    above = built.bgrid[q[:, 1] .> q[:, 2]]
    isempty(above) || @printf "  q(b', y₁) > q(b', y₂) for b' in [%.2f, %.2f]\n" first(above) last(above)

    i_b    = argmin(abs.(built.bgrid .- 0.4))
    out    = issued_from(built, i_b)
    Q      = issuance_price(built, q)
    next_b = vec(sum(out .* built.bgrid; dims = 1)) ./ vec(sum(out; dims = 1))
    @printf "  from b = %.2f the mean next stock b' is %.3f at y₁ and %.3f at y₂, sold at q = %.3f and %.3f\n" built.bgrid[i_b] next_b[1] next_b[2] Q[i_b, 1] Q[i_b, 2]
end

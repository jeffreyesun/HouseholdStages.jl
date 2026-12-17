################################################
# Gomes (2001) — stationary firm cross-section #
################################################

# Partial equilibrium: the discount rate is exogenous, so the outer loop is one
# `solve_steady_state_given_env!` over `(k, z)`. The driver reads the seated investment
# policy and continuation value, and compares the firm against the same firm with free
# equity issuance (λ₀ = λ₁ = 0): the share issuing, the share bunched at zero payout, and
# the cash-flow coefficient in investment regressions on average q and on marginal q. The
# property checked is Gomes's: cash flow loads on average q without financing frictions, at
# least as much as with them, so cash-flow sensitivity does not identify financing constraints.

include("model.jl")

using Printf


# Reading the solved block (reporting only) #
#-------------------------------------------#

"""
Marginal q per `(k, z)` cell: the slope in `k'` of the discounted continuation
`W(k', z) = β·E[V(k', z′) | z]`, a centred difference at the chosen `k'`. `W` is the
`continuation` policy tabulated on the investment argmax, the value its boundary sweep
retained.
"""
function marginal_q(W, k′, p)
    grid = capital_grid(p)
    a    = searchsortedfirst.(Ref(grid), k′)
    lo, hi = max.(a .- 1, 1), min.(a .+ 1, p.N_k)
    zcol = CartesianIndices(k′) .|> I -> I[2]
    return (W[CartesianIndex.(hi, zcol)] .- W[CartesianIndex.(lo, zcol)]) ./ (grid[hi] .- grid[lo])
end

"Weighted least squares of `y` on `[1 X]` with weights `w`."
function wls(y, X, w)
    A = hcat(ones(length(y)), X)
    return (A' * (w .* A)) \ (A' * (w .* y))
end


# Stationary cross-section #
#--------------------------#

"""
Solve the firm at `p` and return its stationary cross-section: payouts, investment
rates, the issuing and zero-payout shares, and the investment regressions.
"""
function gomes_cross_section(p = gomes_params)
    firm = gomes_firm(p)
    res  = solve_steady_state_given_env!(firm, gomes_env(p))
    (; V, Λ) = res

    cells = cell_array(end_layout(firm))
    k, z  = getfield.(cells, :k), getfield.(cells, :z)
    m     = res.moments
    tab   = res.policies
    k′    = tab.k_next

    d      = payout.(p, k, k′, z)
    ik     = investment.(p, k, k′) ./ k
    cf     = z .* k .^ p.α ./ k                         # cash flow over capital

    w = vec(Λ)
    on_average_q  = wls(vec(ik), hcat(vec(V ./ k), vec(cf)), w)
    on_marginal_q = wls(vec(ik), hcat(vec(marginal_q(tab.continuation, k′, p)), vec(cf)), w)
    ik_by_z = m.ik_by_z ./ max.(m.z_mass, eps())

    return (; res, V, Λ, ik, d,
              share_issue = m.issue_mass, share_kink = m.kink_mass,
              mean_ik = m.mean_ik, on_average_q, on_marginal_q, ik_by_z,
              edge_mass = m.edge_mass)
end

"Print one cross-section."
function report(name, c, p)
    @printf "%s (λ₀ = %.2f, λ₁ = %.2f)\n" name p.λ₀ p.λ₁
    @printf "  VFI iters = %d, Λ iters = %d\n" c.res.history.vfi_iters c.res.history.lambda_iters
    @printf "  V finite                  = %s\n" all(isfinite, c.V)
    @printf "  ΣΛ                        = %.8f\n" sum(c.Λ)
    @printf "  mass on grid edges        = %.2e\n" c.edge_mass
    @printf "  mean k                    = %.3f\n" c.res.moments.mean_k
    @printf "  mean i/k                  = %.4f\n" c.mean_ik
    @printf "  share issuing equity      = %.4f\n" c.share_issue
    @printf "  share at zero-payout kink = %.4f\n" c.share_kink
    @printf "  mean i/k by z             = [%s]\n" join((@sprintf("%.3f", x) for x in c.ik_by_z), ", ")
    @printf "  i/k on average q, CF/k    : q %.3f, CF/k %.3f\n" c.on_average_q[2] c.on_average_q[3]
    @printf "  i/k on marginal q, CF/k   : q %.3f, CF/k %.3f   (1/φ = %.1f)\n" c.on_marginal_q[2] c.on_marginal_q[3] 1 / p.φ
end

"Solve the firm with costly issuance and the same firm with free issuance, and compare."
function gomes_steady_state(p = gomes_params; verbosity = 1)
    p_free = GomesParams(; (f => getfield(p, f) for f in fieldnames(GomesParams))..., λ₀ = 0.0, λ₁ = 0.0)
    cost   = gomes_cross_section(p)
    free   = gomes_cross_section(p_free)
    cf_free, cf_cost = free.on_average_q[3], cost.on_average_q[3]
    not_identifying  = cf_free > 0.5 && cf_free >= cf_cost
    if verbosity > 0
        report("Costly equity", cost, p)
        report("Free equity  ", free, p_free)
        @printf "CF/k coefficient on average q: %.3f with free equity, %.3f with costly equity\n" cf_free cf_cost
        @printf "Cash flow loads on average q without financing frictions, at least as much as with them: %s\n" not_identifying
    end
    return (; cost, free, not_identifying)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Gomes (2001) firm cross-section…")
    @time gomes_steady_state()
end

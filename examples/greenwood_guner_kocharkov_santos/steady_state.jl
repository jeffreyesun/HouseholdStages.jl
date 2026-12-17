##########################################################################
# Assortative mating and household income — stationary marriage market #
##########################################################################

# The caller's marriage market: adjust the match costs τ[e, k] = c + t[e, k]
# (t antisymmetric, a transfer between the spouses) until the match matrix is
# symmetric, M[e, k] = M[k, e], with the married share at its target. Each step
# is one inner solve at the env. The sorting and income-inequality statistics
# are read off the stationary distribution over (education, marital state),
# and the Gini is compared with the one random matching of the same married
# people would give, the comparison of Greenwood et al. (2014).

include("model.jl")

using Printf


# Reading the stationary distribution #
#-------------------------------------#

"Match matrix `M[e, k]`: mass of type-e people married to a type-k partner."
match_matrix(M) = M[:, 2:end]

"Pairwise excess demand, in logs: type-e people marrying type k over type-k people marrying type e (antisymmetric)."
pairwise_excess(M) = log.(match_matrix(M) ./ match_matrix(M)')

"Largest pairwise mismatch `|M[e, k] − M[k, e]|` of the match matrix."
match_asymmetry(M) = maximum(abs, match_matrix(M) .- match_matrix(M)')

"""
The same singles, with the married re-paired at random: each married person's
partner is drawn from the married population in proportion to its education mix.
"""
function random_matching(M)
    married = vec(sum(match_matrix(M); dims = 2))
    return hcat(M[:, 1], married .* married' ./ sum(married))
end

"Correlation of own and partner education among the married."
function education_correlation(M)
    K = size(M, 1)
    W = M[:, 2:end] ./ sum(M[:, 2:end])
    e = collect(1:K)
    μ_own, μ_partner = sum(W .* e), sum(W .* e')
    cov = sum(W .* (e .- μ_own) .* (e' .- μ_partner))
    var_own, var_partner = sum(W .* (e .- μ_own) .^ 2), sum(W .* (e' .- μ_partner) .^ 2)
    return cov / sqrt(var_own * var_partner)
end

"""
Households from the individuals: a single is one household; each married person
is half of one (both partners are in the population). Returns incomes and weights.
"""
function households(M, p = params)
    K = size(M, 1)
    cells  = [(e, m) for e in 1:K, m in 0:K]
    income = [household_income(e, m, p) for (e, m) in cells]
    weight = [m == 0 ? M[e, 1] : M[e, m + 1] / 2 for (e, m) in cells]
    return vec(income), vec(weight) ./ sum(weight)
end

"Gini coefficient of a discrete distribution of `x` with weights `ω`."
function gini(x, ω)
    order = sortperm(x)
    x, ω = x[order], ω[order]
    share = cumsum(ω .* x) ./ sum(ω .* x)
    lorenz_area = sum(ω .* (share .+ [0.0; share[1:end-1]]) ./ 2)
    return 1 - 2 * lorenz_area
end

"Variance of log household income among married couples."
function married_log_income_variance(M, p = params)
    K = size(M, 1)
    W = M[:, 2:end] ./ sum(M[:, 2:end])
    y = [log(household_income(e, k, p)) for e in 1:K, k in 1:K]
    μ = sum(W .* y)
    return sum(W .* (y .- μ) .^ 2)
end


# The caller's market clearing #
#------------------------------#

"""
Clear the marriage market by tâtonnement on the match costs `τ = c .+ t`:
where type-e people want type-k partners more than type-k people want type-e
ones, raise the transfer `t[e, k]` the type-e spouse pays (and lower `t[k, e]`
by as much); move the common cost `c` with the gap between the married share
and its target.
"""
function ggks_steady_state(p = params; η = 0.5, tol = 1e-5, maxiter = 500, verbose = false)
    hh = ggks_household(p)
    K  = n_edu(p)
    c, t = 0.0, zeros(K, K)
    for iter in 1:maxiter
        τ   = c .+ t
        res = solve_steady_state_given_env!(hh, ggks_env(τ))
        M   = res.moments.joint_mass
        gap_pair  = pairwise_excess(M)
        gap_share = log(res.moments.married_share / p.married_target)
        gap = max(maximum(abs, gap_pair), abs(gap_share))
        verbose && @printf "    iter %3d  max gap = %.2e\n" iter gap
        gap < tol && return (; res..., M, τ, iters = iter)
        t .+= η / 2 .* gap_pair
        c  += η * gap_share
    end
    error("ggks_steady_state: marriage market did not clear in $maxiter steps")
end

"The sorting and inequality report of a cleared market."
function report(sol, p = params)
    income, weight = households(sol.M, p)
    income_rand, weight_rand = households(random_matching(sol.M), p)
    return (; married_share = sol.moments.married_share,
              corr          = education_correlation(sol.M),
              asymmetry     = match_asymmetry(sol.M),
              gini          = gini(income, weight),
              gini_random   = gini(income_rand, weight_rand),
              var_log_y     = married_log_income_variance(sol.M, p),
              K             = sol.moments.K_supplied,
              ΣΛ            = sum(sol.Λ),
              τ             = sol.τ,
              iters         = sol.iters)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Clearing the marriage market at three strengths of the assortative preference λ…")
    @time for λ in (0.0, 1.5, 3.0)
        rep = report(ggks_steady_state(GGKSParams(; λ)), GGKSParams(; λ))
        @printf "  λ = %.1f  ΣΛ = %.6f  married = %.3f  max|M - Mᵀ| = %.1e  corr(e, e') = %+.3f  Gini = %.4f  (random matching %.4f)  var log y (couples) = %.4f  K = %.3f  (%d steps)\n" λ rep.ΣΛ rep.married_share rep.asymmetry rep.corr rep.gini rep.gini_random rep.var_log_y rep.K rep.iters
        println("           τ[e, k] = ", round.(rep.τ; digits = 3))
    end
end

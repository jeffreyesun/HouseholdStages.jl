###################################################################
# Campbell–Viceira steady state — partial equilibrium              #
###################################################################

# Returns are exogenous, so the outer loop is a single inner V/Λ solve. The check is the
# decomposition of the risky share: with the return and predictor shocks uncorrelated the block
# must reproduce the one-period (myopic) share at every x, and with ρ < 0 it must hold more than
# that, the difference being the intertemporal hedging demand. Both are flat in wealth.

include("model.jl")

using Printf

"The parameters as a named tuple, to rebuild them with one field changed."
params_tuple(p) = NamedTuple{fieldnames(typeof(p))}(getfield.(Ref(p), fieldnames(typeof(p))))

"""
The one-period share at each predictor level `x`: the `θ ∈ [0, θ_max]` maximising
`E[(R_f + θ(x + u))^(1−γ)]/(1−γ)` over the block's own shock nodes, on a fine grid of shares.
"""
function myopic_share(x_grid, p = campbell_viceira_params)
    (; u, weight) = shock_nodes(p)
    θs = range(0.0, p.θ_max; length = 4001)
    one_period(θ, x) = sum(weight .* (p.R_f .+ θ .* (x .+ u)) .^ (1 - p.γ)) / (1 - p.γ)
    return [θs[argmax(one_period.(θs, x))] for x in x_grid]
end

"Per-`(wealth, x)` mean of `y` over the nodes holding mass, inside `[lo, hi]` of the wealth grid; `NaN` elsewhere."
function occupied(y, mass, w_grid; lo, hi, tol = 1e-10)
    keep = (mass .> tol) .& (lo .<= w_grid .<= hi)
    return ifelse.(keep, y ./ max.(mass, tol), NaN)
end

"The mean of each column's non-`NaN` entries."
mean_over_wealth(A) = [sum(filter(!isnan, c)) / count(!isnan, c) for c in eachcol(A)]

"The largest gap, over predictor levels, between the highest and lowest non-`NaN` entry of a column."
max_spread(A) = maximum(c -> -(reverse(extrema(filter(!isnan, c)))...), eachcol(A))

"""
Solve the block and read off, at each predictor level, the risky share across the occupied
wealth nodes in `[0.25·w₀, w_max/4]` and the consumption–wealth ratio. Returns those, the mean
share under the stationary distribution and the stationary `(V, Λ)`.
"""
function cv_solve(p)
    hh  = campbell_viceira_household(p)
    res = solve_steady_state_given_env!(hh, (;))
    m   = res.moments
    w_grid = axis_grid(start_layout(hh), :wealth)
    lo, hi = 0.25 * p.w0, p.w_max / 4
    share    = occupied(m.share_held, m.held, w_grid; lo, hi)
    c_over_w = occupied(m.consumption ./ w_grid, m.mass, w_grid; lo, hi)
    x_mass   = vec(sum(m.held; dims = 1))
    return (; V = res.V, Λ = res.Λ, m, share, c_over_w, x_mass, x_grid = axis_grid(start_layout(hh), :x),
              mean_share = sum(m.share_held) / sum(m.held), history = res.history)
end

"""
Solve the Campbell–Viceira investor at `ρ` and at `ρ = 0`, and report the myopic share, the share
each block chooses and the hedging demand by predictor level, with mass conservation, the spread of
the share across wealth, and the consumption–wealth ratio.
"""
function campbell_viceira_steady_state(p = campbell_viceira_params; verbosity = 1)
    base    = cv_solve(p)
    nohedge = cv_solve(CampbellViceiraParams(; params_tuple(p)..., ρ = 0.0))
    (; x_grid, x_mass) = base
    myopic = myopic_share(x_grid, p)
    θ_base, θ_zero = mean_over_wealth(base.share), mean_over_wealth(nohedge.share)
    hedging = θ_base .- myopic
    mean_myopic = sum(x_mass .* myopic) / sum(x_mass)

    if verbosity > 0
        @printf "Campbell–Viceira investor (γ = %.1f, R_f = %.2f, x̄ = %.3f, σ_u = %.2f, σ_x = %.3f, φ = %.2f, ρ = %.2f)\n" p.γ p.R_f p.x̄ p.σ_u p.σ_x p.φ p.ρ
        @printf "  ΣΛ = %.10f (ρ = %.2f),  %.10f (ρ = 0)\n" sum(base.Λ) p.ρ sum(nohedge.Λ)
        @printf "  mean wealth = %.4f;  x under Λ: mean %.4f, sd %.4f\n" base.m.mean_wealth sum(x_mass .* x_grid) sqrt(sum(x_mass .* (x_grid .- sum(x_mass .* x_grid)) .^ 2))
        @printf "  share spread across wealth, max over x: %.3f (ρ = %.2f), %.3f (ρ = 0)\n" max_spread(base.share) p.ρ max_spread(nohedge.share)
        println("       x     mass   myopic   ρ = 0   ρ = $(p.ρ)  hedging   c/w")
        for j in eachindex(x_grid)
            @printf "  %6.3f  %7.4f  %6.3f  %6.3f  %8.3f  %7.3f  %6.4f\n" x_grid[j] x_mass[j] myopic[j] θ_zero[j] θ_base[j] hedging[j] mean_over_wealth(base.c_over_w)[j]
        end
        @printf "  ρ = 0 block vs myopic share: max |gap| = %.3f\n" maximum(abs.(θ_zero .- myopic))
        @printf "  mean share under Λ: total %.3f, myopic %.3f, hedging %.3f (%.0f%% of total)\n" base.mean_share mean_myopic (base.mean_share - mean_myopic) 100 * (base.mean_share - mean_myopic) / base.mean_share
        @printf "  VFI iters = %d, Λ iters = %d\n" base.history.vfi_iters base.history.lambda_iters
    end
    return (; base, nohedge, myopic, θ_base, θ_zero, hedging)
end

# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Campbell–Viceira investor's steady state…")
    @time campbell_viceira_steady_state()
end

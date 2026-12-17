##############################################################################
# Laibson (1997) — the decision side, against Section IV.A's example         #
##############################################################################

# Not a steady state, though the file keeps the examples' name: at δR = e^{ρg} the normalised
# illiquid wealth the household starts with is the one it keeps, so it selects no one distribution.
# The driver solves the selves' equilibrium by hand, each pass the period's `backward!` and then the
# long-run value W = (V − (1 − β)·u(c))/β, follows Section IV.A's consumer along the solved policies
# from x0 = 0 and two endowments z0, compares the path with the closed form, and pushes a unit mass
# through two periods' `forward!`.

include("model.jl")

using Printf, Statistics


# Solving the selves' equilibrium #
#---------------------------------#

"Consumption c = m − ℓ on the `cash` layout's cells at the policy last solved."
consumption_policy(hh, ms) = ms .- persisted(components(hh.save)[1]).destinations

"""
Iterate W ↦ (V − (1 − β)·u(c))/β until the largest change is below `tol`, from the last self's
W = log m, so each pass is one more period of the finite game: the period's `backward!` takes W′
plus the trend's g/(1 − δ) to each self's value V and policy c.
"""
function solve_laibson(hh, p; tol = 1e-8, maxiter = 5000)
    (; cash) = laibson_layouts(p)
    ms = axis_grid(cash, :liquid)
    δ  = long_run_δ(p)
    W  = log.(ms) .* ones(1, length(axis_grid(cash, :illiquid)), 2)
    iterations = maxiter
    for it in 1:maxiter
        V   = copy(backward!(hh.period, W .+ p.g / (1 - δ), NamedTuple()))
        Wn  = (V .- (1 - p.β) .* log.(consumption_policy(hh, ms))) ./ p.β
        gap = maximum(abs.(Wn .- W))
        W   = Wn
        gap < tol && (iterations = it; break)
    end
    return (; W, iterations)
end


# Following one consumer #
#------------------------#

"Linear interpolation of `ys` on the ascending grid `xs` at `x`, clamped to the grid."
function interpolate(xs, ys, x)
    i = clamp(searchsortedlast(xs, x), 1, length(xs) - 1)
    t = clamp((x - xs[i]) / (xs[i + 1] - xs[i]), 0, 1)
    return (1 - t) * ys[i] + t * ys[i + 1]
end

"Bilinear interpolation of the matrix `Z` on the grids `xs` × `ys` at `(x, y)`."
function interpolate(xs, ys, Z, x, y)
    j = clamp(searchsortedlast(ys, y), 1, length(ys) - 1)
    t = clamp((y - ys[j]) / (ys[j + 1] - ys[j]), 0, 1)
    return (1 - t) * interpolate(xs, Z[:, j], x) + t * interpolate(xs, Z[:, j + 1], x)
end

"""
The normalised path of a consumer starting in period 1 (odd) with x0 and z0, read off the solved
policies for `T` periods: consumption, income, cash on hand and the illiquid wealth a at each start.
"""
function follow_path(hh, p; z0 = p.z0, T = 60)
    (; cash) = laibson_layouts(p)
    ms, as = axis_grid(cash, :liquid), axis_grid(cash, :illiquid)
    left   = persisted(components(hh.save)[1]).destinations
    freed  = persisted(hh.free).destinations
    incomes, R̃ = (p.y_odd, p.y_even), detrended_R(p)
    m, a, k = p.y_odd + R̃ * p.x0, R̃ * z0, 1
    path = (; c = Float64[], y = Float64[], m = Float64[], a = Float64[])
    for _ in 1:T
        ℓ = interpolate(ms, as, left[:, :, k], m, a)
        push!(path.c, m - ℓ); push!(path.y, incomes[k]); push!(path.m, m); push!(path.a, a)
        saved = R̃ * (a + ℓ)
        x     = interpolate(as, freed[1, :, k], saved)
        a, k  = saved - x, 3 - k
        m     = incomes[k] + x
    end
    return path
end

"The OLS slope of Δ ln c on Δ ln y, both in levels, the trend e^{gt} restored."
function excess_sensitivity(c, y, g)
    t  = eachindex(c)
    dc = diff(log.(c) .+ g .* t)
    dy = diff(log.(y) .+ g .* t)
    return sum((dy .- mean(dy)) .* (dc .- mean(dc))) / sum((dy .- mean(dy)) .^ 2)
end

"""
Section IV.A's even-period consumption, normalised: the path that exhausts the budget,
y̲ + z0·(R̃² − 1), and the paper's printed y̲ + z0·(1 − e^{2g}/R²), with the slopes their 2-cycles give.
"""
function closed_form(p; z0 = p.z0)
    R̃   = detrended_R(p)
    two = c_even -> excess_sensitivity(repeat([p.y_odd, c_even], 30), repeat([p.y_odd, p.y_even], 30), p.g)
    exhausting, printed = p.y_even + z0 * (R̃^2 - 1), p.y_even + z0 * (1 - exp(2p.g) / p.R^2)
    return (; exhausting, printed, slope_exhausting = two(exhausting), slope_printed = two(printed))
end


# Pushing mass #
#--------------#

"""
Push a unit mass at the cash-on-hand node of period 1 nearest (ȳ, R̃·z0) through two periods'
`forward!`: the mass and the mean illiquid wealth after each.
"""
function push_mass(hh, p)
    (; cash) = laibson_layouts(p)
    ms, as = axis_grid(cash, :liquid), axis_grid(cash, :illiquid)
    Λ = zeros(length(ms), length(as), 2)
    Λ[argmin(abs.(ms .- p.y_odd)), argmin(abs.(as .- detrended_R(p) * p.z0)), 1] = 1.0
    Λ1 = copy(forward!(hh.period, Λ))
    Λ2 = copy(forward!(hh.period, Λ1))
    mean_a = Λ -> sum(Λ .* reshape(as, 1, :, 1))
    return (; start_a = mean_a(Λ), mass = (sum(Λ1), sum(Λ2)), mean_a = (mean_a(Λ1), mean_a(Λ2)))
end


# Driver #
#--------#

"""
Solve the selves' equilibrium at Section IV.A's parameters, follow its consumer from z0 = 3 and
z0 = 2, and print each path against the closed form, with a unit mass pushed two periods.
"""
function laibson_example(p = laibson_params; z0s = (p.z0, 2.0), verbosity::Int = 1)
    hh  = laibson_household(p)
    sol = solve_laibson(hh, p)
    (; cash) = laibson_layouts(p)
    ms   = axis_grid(cash, :liquid)
    left = persisted(components(hh.save)[1]).destinations
    rows = map(z0s) do z0
        path = follow_path(hh, p; z0)
        (; z0, path, closed_form(p; z0)..., slope = excess_sensitivity(path.c, path.y, p.g),
           cash_gap = maximum(abs.(path.c .- path.m)))
    end
    pushed = push_mass(hh, p)
    if verbosity > 0
        @printf("Laibson IV.A: β = %.2f, R = %.2f, g = %.2f, δ = %.6f, ȳ = %.1f, y̲ = %.1f, x0 = %.0f; %d × %d nodes, step %.4f\n",
                p.β, p.R, p.g, long_run_δ(p), p.y_odd, p.y_even, p.x0, length(ms), length(axis_grid(cash, :illiquid)), grid_step(p))
        @printf("%d passes; consumption at the liquidity corner on %.1f%% of the cells\n",
                sol.iterations, 100 * mean(left .== 0))
        println("normalised path from period 1, odd periods first:")
        println("  z0    c odd range        c even range        exhausting   printed      max |c − m|   a, periods 1 and 59   R̃·z0")
        for r in rows
            odd, even = r.path.c[1:2:end], r.path.c[2:2:end]
            @printf("  %.1f   %.5f–%.5f   %.5f–%.5f   %.5f      %.5f      %.1e       %.5f, %.5f      %.5f\n",
                    r.z0, extrema(odd)..., extrema(even)..., r.exhausting, r.printed, r.cash_gap,
                    r.path.a[1], r.path.a[59], detrended_R(p) * r.z0)
        end
        println("slope of Δ ln c on Δ ln y over 60 periods (the paper's, at z0 = 3: .40):")
        for r in rows
            @printf("  z0 = %.1f: path %.4f, exhausting 2-cycle %.4f, printed 2-cycle %.4f\n",
                    r.z0, r.slope, r.slope_exhausting, r.slope_printed)
        end
        @printf("unit mass at (%.3f, %.3f), odd: mass %.15f, %.15f; mean a %.5f, %.5f after one and two periods\n",
                p.y_odd, pushed.start_a, pushed.mass..., pushed.mean_a...)
    end
    return (; sol, rows, pushed)
end

if abspath(PROGRAM_FILE) == @__FILE__
    laibson_example()
end

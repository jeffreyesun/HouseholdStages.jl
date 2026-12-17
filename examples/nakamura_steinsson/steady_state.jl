##########################################################################
# Nakamura and Steinsson (2010) — steady state                            #
##########################################################################
#
# Partial equilibrium at a fixed inflation rate: one stationary V/Λ solve of the multi-sector block,
# a period being a month and each sector's mass fixed at its expenditure weight. The properties
# checked are the paper's: the frequency of price change is skewed across sectors, so the
# expenditure-weighted mean frequency is more than twice the weighted median; and free resets add
# small price changes, more than a second solve with the free-reset probability set to zero has.

include("model.jl")

using Printf

"""
Per-sector price-change statistics from the reset leaves' moments: frequency, the share of changes
made at a free opportunity, the mean absolute size, and the share of changes below 5%.
"""
function sector_stats(m)
    mass, changes = vec(m.sector_mass), vec(m.changes)
    (; freq       = changes ./ mass,
       free_share = vec(m.free_changes) ./ changes,
       mean_size  = vec(m.change_sizes) ./ changes,
       small      = vec(m.small) ./ changes,
       price      = vec(m.sector_price) ./ mass,
       mass)
end

"The expenditure-weighted median: the first value, in sorted order, at which the cumulative weight reaches one half."
function weighted_median(x, w)
    order = sortperm(x)
    return x[order[findfirst(>=(sum(w) / 2), cumsum(w[order]))]]
end

"The same parameters with every sector's free-reset probability set to zero."
function without_free_resets(p)
    fields = NamedTuple{fieldnames(NSParams)}(map(f -> getfield(p, f), fieldnames(NSParams)))
    return NSParams(; merge(fields, (; α = zeros(n_sectors(p))))...)
end

"Solve the multi-sector block from the weighted initial distribution."
function ns_solve(p)
    firm = ns_firm(p)
    return solve_steady_state_given_env!(firm, (; p.r, p.π); Λ_init = ns_initial(firm, p), vfi_maxiter = 20_000)
end

"""
Solve the Nakamura–Steinsson block and report per-sector frequencies, sizes and free-reset shares,
the mean and median frequency, and the share of small changes with and without free resets.
"""
function ns_steady_state(p = ns_params; verbosity = 1)
    res = ns_solve(p)
    st  = sector_stats(res.moments)
    mean_freq   = sum(st.freq .* st.mass) / sum(st.mass)
    median_freq = weighted_median(st.freq, st.mass)
    small_all   = sum(st.small .* st.freq .* st.mass) / sum(st.freq .* st.mass)
    size_all    = sum(st.mean_size .* st.freq .* st.mass) / sum(st.freq .* st.mass)
    price_mass  = res.moments.price_mass

    no_free  = sector_stats(ns_solve(without_free_resets(p)).moments)
    small_nf = sum(no_free.small .* no_free.freq .* no_free.mass) / sum(no_free.freq .* no_free.mass)

    if verbosity > 0
        @printf "Nakamura–Steinsson multi-sector menu costs, one period a month (ε = %.1f, ρ_z = %.2f)\n" p.ε p.ρ_z
        @printf "  π = %.5f a month (%.1f%% a year), r = %.5f a month, price-grid step = %.3f\n" p.π 100 * ((1 + p.π)^12 - 1) p.r p.δ
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
        @printf "  V finite everywhere = %s\n" all(isfinite, res.V)
        @printf "  ΣΛ                  = %.8f\n" sum(res.Λ)
        @printf "  mass on the price grid's bottom and top steps = %.2e, %.2e\n" first(price_mass) last(price_mass)
        println("  sector  weight  F        σ_z    α     freq    free share  mean |Δp|  small share  mean price")
        for s in 1:n_sectors(p)
            @printf "  %d       %.2f    %.4f   %.3f  %.3f %.4f  %.4f      %.4f     %.4f       %.4f\n" s st.mass[s] p.F[s] p.σ_z[s] p.α[s] st.freq[s] st.free_share[s] st.mean_size[s] st.small[s] st.price[s]
        end
        @printf "  mean frequency   = %.4f\n" mean_freq
        @printf "  median frequency = %.4f\n" median_freq
        @printf "  mean |Δp| over all changes = %.4f\n" size_all
        @printf "  share of changes below 5%%: %.4f with free resets, %.4f without\n" small_all small_nf
        @printf "  frequency falls with the menu cost = %s\n" issorted(st.freq)
    end
    return (; V = res.V, Λ = res.Λ, st, mean_freq, median_freq, size_all, small_all, small_nf)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Nakamura–Steinsson multi-sector steady state…")
    @time res = ns_steady_state()
    @assert abs(sum(res.Λ) - 1) < 1e-6 "stationary mass leaked"
    @assert issorted(res.st.freq) "frequency does not fall with the menu cost"
    @assert res.mean_freq > 2 * res.median_freq "mean frequency is not more than twice the median"
    @assert res.small_all > res.small_nf "free resets do not add small price changes"
end

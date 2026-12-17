###########################################################################
# Guvenen–Kuruşçu — per-type Ben-Porath life cycle + cross-type aggregation #
###########################################################################

# Partial equilibrium (the skill price `R` is exogenous), so there is no market to
# clear. The block is the `⊕`-over-types `product` of the per-type Ben-Porath
# blocks; `solve_transition_given_env_path!` runs it along an age-indexed `env`
# path whose ability vector gives each type its own profile, so the whole
# population's life cycle is one solve. The per-type cross-sections are then read
# off the block's by-type moments and the solved paths — the `⊕`-over-types as one
# block, not a driver-side loop.
#
# Headline result (the paper's): higher-ability types face a lower effort cost of
# producing human capital, invest more, and reach higher human capital → a wider
# lifetime-earnings distribution across the population than any single type displays.

include("model.jl")

using Printf

"Env for age `t`: the skill price and every type's ability `a(t, k)`, indexed by type position."
gk_env_at(t::Integer, p = gk_params) = (; R = p.R, a = [ability_at_age(t, k, p) for k in 1:length(p.type_names)])

"""
Solve the population's Ben-Porath life cycle with one transition-path solve along
the age-indexed `env` path: `gk_household`'s per-type blocks run their own slices,
backward from the terminal `V_{T} = 0` and forward from a unit point mass at `h0`.
Returns the per-type life-cycle profiles: `mean_h_by_age`, `earnings_by_age`,
`lifetime_mean_h`, `lifetime_earn`, the age-by-age value `V_by_age`, and the
`N_h × N_age` cohort panel `Λ_panel`.
"""
function gk_life_cycles(p = gk_params)
    n_types = length(p.type_names)
    hh      = gk_household(p)
    h_grid  = collect(Float64, axis_grid(start_layout(hh), :h))
    i0      = argmin(abs.(h_grid .- p.h0))

    env_path = [gk_env_at(t, p) for t in 1:p.N_age]
    Λ_0      = zeros(length(h_grid), n_types)
    Λ_0[i0, :] .= 1.0
    res = solve_transition_given_env_path!(hh, env_path; Λ_0, V_T = zeros(length(h_grid), n_types))

    mean_h_by_age   = [[res.moments_path[t].mean_h[k]        for t in 1:p.N_age] for k in 1:n_types]
    earnings_by_age = [[res.moments_path[t].mean_earnings[k] for t in 1:p.N_age] for k in 1:n_types]
    V_by_age        = [[res.V_path[t][:, k] for t in 1:p.N_age] for k in 1:n_types]
    Λ_panel         = [[res.Λ_path[t][:, k] for t in 1:p.N_age] for k in 1:n_types]

    return [(; mean_h_by_age   = mean_h_by_age[k],
               earnings_by_age = earnings_by_age[k],
               lifetime_mean_h = sum(mean_h_by_age[k]) / p.N_age,
               lifetime_earn   = sum(earnings_by_age[k]),
               V_by_age        = V_by_age[k],
               Λ_panel         = reduce(hcat, Λ_panel[k])) for k in 1:n_types]
end

"""
Solve the Guvenen–Kuruşçu economy: one life-cycle solve of the `⊕`-over-types
block, then aggregate the per-type cross-sections weighted by population shares.
Reports per-type mean human capital and lifetime earnings, the population-weighted
aggregate, and the lifetime-earnings inequality across types (the paper's
headline). Returns per-type results, the weighted age profiles, and a between-type
lifetime-earnings spread.
"""
function gk_economy(p = gk_params; verbosity = 1)
    n_types  = length(p.type_names)
    per_type = gk_life_cycles(p)

    # Population-weighted aggregate age profiles (the ⊕-over-types cross-section).
    agg_mean_h   = sum(p.type_share[k] .* per_type[k].mean_h_by_age   for k in 1:n_types)
    agg_earnings = sum(p.type_share[k] .* per_type[k].earnings_by_age for k in 1:n_types)

    type_lifetime_earn = [per_type[k].lifetime_earn for k in 1:n_types]
    type_lifetime_h    = [per_type[k].lifetime_mean_h for k in 1:n_types]
    # Headline inequality measure: ratio of top-type to bottom-type lifetime earnings.
    earn_ratio_hi_lo = type_lifetime_earn[end] / type_lifetime_earn[1]

    if verbosity > 0
        all_V_finite = all(all(all.(isfinite, r.V_by_age)) for r in per_type)
        all_mass_ok  = all(all(isapprox.(sum(r.Λ_panel; dims = 1), 1.0; atol = 1e-8)) for r in per_type)
        @printf "Guvenen–Kuruşçu human capital with permanent ability types\n"
        @printf "  (N_age = %d, γ = %.2f, δ = %.2f, R = %.2f, n_types = %d)\n" p.N_age p.γ p.δ p.R n_types
        @printf "  V finite (all types)        = %s\n" all_V_finite
        @printf "  cohort mass conserved (all) = %s\n" all_mass_ok
        println("  ── per ability type ──────────────────────────────────────────")
        @printf "  %-6s %7s %7s %9s %10s %12s\n" "type" "share" "a_y→a_o" "peak h" "life h̄" "life earn"
        for k in 1:n_types
            r = per_type[k]
            @printf "  %-6s %7.2f  %.2f→%.2f %9.3f %10.3f %12.3f\n" String(p.type_names[k]) p.type_share[k] p.a_young[k] p.a_old[k] maximum(r.mean_h_by_age) r.lifetime_mean_h r.lifetime_earn
        end
        println("  ──────────────────────────────────────────────────────────────")
        @printf "  population-weighted lifetime h̄  = %.3f\n" sum(agg_mean_h) / p.N_age
        @printf "  population-weighted lifetime earn = %.3f\n" sum(agg_earnings)
        @printf "  lifetime-earnings ratio high/low  = %.3f  (headline inequality)\n" earn_ratio_hi_lo
    end
    return (; per_type, agg_mean_h, agg_earnings, type_lifetime_earn, type_lifetime_h,
              earn_ratio_hi_lo)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving Guvenen–Kuruşçu human capital with permanent ability types…")
    @time gk_economy()
end

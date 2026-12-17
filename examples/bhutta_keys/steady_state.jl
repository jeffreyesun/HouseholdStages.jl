######################################################################
# Bhutta and Keys (2016) — steady state                                #
######################################################################
#
# Partial equilibrium (the liquid return and the rate and house-price processes are exogenous): one
# stationary V/Λ solve. The properties checked are the paper's: cash-out refinancing and the equity
# extracted rise with house prices, and cash-out refinancing is more frequent when the market rate is
# below the household's locked rate.

include("model.jl")

using Printf

"""
Solve the Bhutta–Keys block and report mean balances, cash-out and extraction by house price, and the
refinancing rate by whether the market rate is below, at or above the locked rate.
"""
function bhutta_keys_steady_state(p = bhutta_keys_params; verbosity = 1)
    hh  = bhutta_keys_household(p)
    res = solve_steady_state_given_env!(hh, (;))
    m   = res.moments

    owners    = vec(m.owners)
    cash_out  = vec(m.cash_out) ./ owners
    extracted = vec(m.extracted) ./ owners
    refi, facing = m.refinancing, m.facing                     # (lock, mkt)
    gap  = [lock - mkt for lock in p.r_grid, mkt in p.r_grid]
    rate_by_gap(sel) = sum(refi[sel]) / sum(facing[sel])
    below, level, above = rate_by_gap(gap .> 0), rate_by_gap(gap .== 0), rate_by_gap(gap .< 0)
    cash_out_by_gap(sel) = sum(m.cash_out_by_rates[sel]) / sum(facing[sel])
    co_below, co_level, co_above = cash_out_by_gap(gap .> 0), cash_out_by_gap(gap .== 0), cash_out_by_gap(gap .< 0)

    if verbosity > 0
        @printf "Bhutta–Keys equity extraction (β = %.2f, κ = %.3f, θ_ltv = %.2f, r_a = %.3f)\n" p.β p.κ p.θ_ltv p.r_a
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
        @printf "  V finite everywhere = %s\n" all(isfinite, res.V)
        @printf "  ΣΛ                  = %.8f\n" sum(res.Λ)
        @printf "  mean liquid wealth  = %.4f\n" m.mean_wealth
        @printf "  mean mortgage       = %.4f\n" m.mean_mortgage
        @printf "  mean locked rate    = %.4f\n" m.mean_lock
        @printf "  refinancing rate    = %.4f,  cash-out rate = %.4f\n" sum(refi) / sum(facing) sum(m.cash_out) / sum(owners)
        @printf "  cash-out rate by house price %s: [%s]\n" string(p.hp_grid) join((@sprintf("%.4f", x) for x in cash_out), ", ")
        @printf "  equity extracted by house price:  [%s]\n" join((@sprintf("%.4f", x) for x in extracted), ", ")
        @printf "  refinancing rate, market rate below / at / above the locked rate: %.4f / %.4f / %.4f\n" below level above
        @printf "  cash-out rate, market rate below / at / above the locked rate:    %.4f / %.4f / %.4f\n" co_below co_level co_above
        @printf "  extraction rises with house prices      = %s\n" issorted(cash_out) && issorted(extracted)
        @printf "  refinancing highest when rates have fallen = %s\n" below > level && below > above
        @printf "  cash-out highest when rates have fallen    = %s\n" co_below > co_level && co_below > co_above
    end
    return (; V = res.V, Λ = res.Λ, m, cash_out, extracted, below, level, above, co_below, co_level, co_above)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Bhutta–Keys equity-extraction steady state…")
    @time res = bhutta_keys_steady_state()
    @assert abs(sum(res.Λ) - 1) < 1e-6 "stationary mass leaked"
    @assert issorted(res.cash_out) && issorted(res.extracted) "extraction does not rise with house prices"
    @assert res.below > res.level && res.below > res.above "refinancing is not highest when rates have fallen"
    @assert res.co_below > res.co_level && res.co_below > res.co_above "cash-out is not highest when rates have fallen"
end

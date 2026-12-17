######################################################################
# Postel-Vinay and Robin (2002) — steady state                         #
######################################################################
#
# Partial equilibrium given the firm distribution. The wage schedule is an outer fixed point, as a
# price would be: solve V at the schedule, move each wage by the gap between the worker's value and
# its rival's full-surplus value, `V(q, q) − V(p, q)`, and repeat. The properties checked are the
# sequential-auction model's: at the fixed point a worker's value depends only on its best rival;
# the rival's value is the closed-form `Ŵ(q)`; wages rise with the rival, within jobs, through
# counteroffers; and some workers accept a wage cut to move to a more productive firm.

include("model.jl")

using Printf

"""
Per-period flows out of the stationary distribution: the rate of job-to-job moves, the rate of
counteroffer raises, and the share of moves that cut the wage. The population facing bids is the
employed who survive separation, `(1−δ)·Λ(p, q)`; each bid `p_k` is a move if `p_k > p` and a raise
if `q < p_k ≤ p`. The three masses are the block's `move_mass`, `raise_mass` and `cut_mass` moments.
"""
function auction_flows(m, par = pvr_params)
    employed = 1 - m.unemployment
    return (; move_rate = m.move_mass / employed,
              raise_rate = m.raise_mass / employed,
              cut_share = m.cut_mass / m.move_mass)
end


# The wage schedule as an outer fixed point #
#-------------------------------------------#

"The gap `V(q, q) − V(p, q)` on every firm state below the diagonal; zero elsewhere."
function value_gap(V, par = pvr_params)
    levels = ladder(par)
    return [p != par.b && q < p ? V[iq, iq] - V[ip, iq] : 0.0 for (ip, p) in enumerate(levels), (iq, q) in enumerate(levels)]
end

"The worker's value on the `(p, q)` ladder at wage schedule `φ`, from the stage's own solve."
solved_value(hh, φ) = solve_vfi_steady_state_given_env!(hh, pvr_env(φ); tol = 1e-11).V[:, :, 1]

"""
Iterate the wage schedule to `V(p, q) = V(q, q)`: each wage below the diagonal moves by `κ` times
its value gap, `κ = 1 − β(1−δ)` the weight of one period's wage in a job's value; the diagonal
`φ(p, p) = p` and unemployment's `b` stay fixed.
"""
function solve_wages(hh, par = pvr_params; tol = 1e-8, maxiter = 2000)
    κ = 1 - par.β * (1 - par.δ)
    φ = initial_wages(par)
    for iter in 1:maxiter
        gap = value_gap(solved_value(hh, φ), par)
        maximum(abs, gap) < tol && return (; φ, iter)
        φ = φ .+ κ .* gap
    end
    error("wage schedule did not converge in $maxiter iterations")
end

"""
Solve the Postel-Vinay–Robin worker block at its fixed-point wage schedule and report
unemployment, wages against productivity, the value gaps, and the auction flows.
"""
function pvr_steady_state(par = pvr_params; verbosity = 1)
    hh  = pvr_household(par)
    (; φ, iter) = solve_wages(hh, par)
    res = solve_steady_state_given_env!(hh, pvr_env(φ); vfi_tol = 1e-11)
    m   = res.moments
    levels = ladder(par)
    V   = res.V[:, :, 1]
    Λ   = res.Λ[:, :, 1]

    gap_V    = maximum(abs, value_gap(V, par))
    gap_diag = maximum(abs(V[i, i] - full_value(x, par)) for (i, x) in enumerate(levels) if x != par.b)
    flows    = auction_flows(m, par)
    emp      = 1 - m.unemployment
    firms    = 2:length(levels)
    wages_below  = all(φ[ip, iq] <= levels[ip] + 1e-12 for ip in firms for iq in 1:ip)
    rise_w_rival = all(φ[ip, iq] < φ[ip, iq + 1] for ip in firms for iq in 1:ip-1)

    if verbosity > 0
        @printf "Postel-Vinay–Robin sequential auctions (β = %.2f, b = %.2f, δ = %.3f, λ0 = %.2f, λ1 = %.2f)\n" par.β par.b par.δ par.λ0 par.λ1
        @printf "  wage iterations = %d, VFI iters = %d, Λ iters = %d\n" iter res.history.vfi_iters res.history.lambda_iters
        @printf "  ΣΛ                        = %.8f\n" sum(Λ)
        @printf "  unemployment              = %.4f\n" m.unemployment
        @printf "  mean wage of employed     = %.4f\n" m.wage_bill / emp
        @printf "  mean productivity         = %.4f\n" m.output / emp
        @printf "  wage share of output      = %.4f\n" m.wage_bill / m.output
        @printf "  max |V(p,q) − V(q,q)|     = %.2e\n" gap_V
        @printf "  max |V(q,q) − Ŵ(q)|       = %.2e\n" gap_diag
        @printf "  job-to-job move rate      = %.4f per period\n" flows.move_rate
        @printf "  counteroffer raise rate   = %.4f per period\n" flows.raise_rate
        @printf "  share of moves with a cut = %.4f\n" flows.cut_share
        @printf "  wage ≤ productivity       = %s\n" wages_below
        @printf "  wage rises with the rival = %s\n" rise_w_rival
    end
    return (; φ, V, Λ, m, gap_V, gap_diag, flows, wages_below, rise_w_rival)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Postel-Vinay–Robin sequential-auction steady state…")
    @time res = pvr_steady_state()
    @assert abs(sum(res.Λ) - 1) < 1e-6 "stationary mass leaked"
    @assert res.gap_V < 1e-6 "the wage schedule did not equalise V(p, q) with V(q, q)"
    @assert res.gap_diag < 1e-6 "the rival's value is not Ŵ(q)"
    @assert res.wages_below && res.rise_w_rival "wages exceed productivity or fall with the rival"
    @assert res.flows.raise_rate > 0 && res.flows.cut_share > 0 "no counteroffers or no wage cuts"
end

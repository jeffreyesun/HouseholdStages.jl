##############################################
# Midrigan and Xu (2014) — partial-equilibrium SS #
##############################################

# `r` and `w` are exogenous, so the outer loop is a single inner V/Λ solve. The driver
# reports the modern share and the capital misallocation among modern producers off the
# moments at the end of the chain, and the entry and exit rates and the entry threshold off
# the switcher mass and total mass attached to `PayEntry`, kept over (cash-on-hand, z, sector).

include("model.jl")

using Printf

"Least positive mass a cell needs to count as populated."
const POPULATED = 1e-12

"""
Entry threshold by productivity, in start-of-period net worth, over populated traditional cells:
the least net worth whose cash-on-hand `(1+r)a + w` has a majority switching (`Inf` where no
populated cell does), and whether, among populated cells, entry is an upper set in wealth at every `z`.
"""
function entry_thresholds(share, populated, cash_grid, p)
    enters  = populated[:, :, 1] .& (share[:, :, 1] .> 0.5)
    stays   = populated[:, :, 1] .& .!enters
    cash_lo = [any(enters[:, j]) ? cash_grid[findfirst(enters[:, j])] : Inf for j in axes(enters, 2)]
    upper   = all(j -> !any(enters[:, j]) || !any(stays[findfirst(enters[:, j]):end, j]), axes(enters, 2))
    return (; a_star = max.((cash_lo .- p.w) ./ (1 + p.r), p.a_min), upper)
end

"Solve the steady state and return `V`, `Λ`, the moments, entry and exit rates, and entry thresholds."
function midrigan_xu_steady_state(p = midrigan_xu_params)
    hh  = midrigan_xu_household(p)
    env = midrigan_xu_env(p)
    res = solve_steady_state_given_env!(hh, env)
    (; layout) = midrigan_xu_layouts(p)
    m          = res.moments
    switchers, mass = m.switch_mass, m.cell_mass
    populated  = mass .> POPULATED
    share      = ifelse.(populated, switchers ./ max.(mass, POPULATED), 0.0)
    entry_rate = sum(switchers[:, :, 1]) / sum(mass[:, :, 1])
    exit_rate  = sum(switchers[:, :, 2]) / sum(mass[:, :, 2])
    thresholds = entry_thresholds(share, populated, axis_grid(layout, :wealth), p)
    return (; res.V, res.Λ, res.history, moments = m, entry_rate, exit_rate,
              thresholds, z_grid = axis_grid(layout, :z))
end

"Share constrained and mean and standard deviation of log MPK among modern producers."
function misallocation(m)
    share = m.modern_share
    mean_log_mpk = m.modern_log_mpk / share
    std_log_mpk  = sqrt(max(0.0, m.modern_log_mpk_sq / share - mean_log_mpk^2))
    return (; constrained = m.modern_constrained / share, mean_log_mpk, std_log_mpk)
end

"Patient producers, β(1+r) close to one, for the self-financing comparison."
const midrigan_xu_patient = MidriganXuParams(; β = 0.955)


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = midrigan_xu_params
    println("Solving the Midrigan–Xu entry steady state (partial equilibrium)…")
    @printf "  λ = %.2f, F = %.2f, w = %.2f, r = %.3f, β = %.3f\n" p.λ p.F p.w p.r p.β
    @time out = midrigan_xu_steady_state(p)
    (; V, Λ, history, moments, entry_rate, exit_rate, thresholds, z_grid) = out
    m = moments
    share = m.modern_share
    mis   = misallocation(m)

    println("\n--- Solve ---")
    @printf "  mass ΣΛ             : %.8f\n" sum(Λ)
    @printf "  V finite            : %s\n" all(isfinite, V)
    @printf "  VFI / Λ iterations  : %d / %d\n" history.vfi_iters history.lambda_iters

    println("\n--- Sectors ---")
    @printf "  mean net worth E[a]          : %.4f\n" m.mean_a
    @printf "  modern share                 : %.4f\n" share
    @printf "  entry rate (of traditional)  : %.4f\n" entry_rate
    @printf "  exit rate (of modern)        : %.4f\n" exit_rate
    @printf "  modern capital per producer  : %.4f\n" m.modern_k / share
    @printf "  modern output per producer   : %.4f\n" m.modern_output / share

    println("\n--- Misallocation among modern producers ---")
    @printf "  share collateral-constrained : %.4f\n" mis.constrained
    @printf "  mean log MPK                 : %.4f   (frictionless: log(r+δ) = %.4f)\n" mis.mean_log_mpk log(p.r + p.δ)
    @printf "  std  log MPK                 : %.4f   (frictionless: 0)\n" mis.std_log_mpk

    println("\n--- Entry threshold a*(z): least net worth at which a traditional producer enters (populated cells) ---")
    for (z, a) in zip(z_grid, thresholds.a_star)
        @printf "  z = %6.3f   a* = %s\n" z (isfinite(a) ? @sprintf("%8.3f", a) : "   never")
    end
    finite = filter(isfinite, thresholds.a_star)
    @printf "  entry is an upper set in a at every z : %s\n" thresholds.upper
    @printf "  a*(z) nonincreasing in z              : %s\n" all(diff(finite) .<= 1e-9)

    q = midrigan_xu_patient
    pat = midrigan_xu_steady_state(q)
    pm, pmis = pat.moments, misallocation(pat.moments)
    @printf "\n--- Patient producers: β = %.3f, β(1+r) = %.4f ---\n" q.β q.β * (1 + q.r)
    @printf "  mass ΣΛ                      : %.8f\n" sum(pat.Λ)
    @printf "  mean net worth E[a]          : %.4f\n" pm.mean_a
    @printf "  modern share                 : %.4f\n" pm.modern_share
    @printf "  entry rate (of traditional)  : %.4f\n" pat.entry_rate
    @printf "  share collateral-constrained : %.4f\n" pmis.constrained
    @printf "  std  log MPK                 : %.4f\n" pmis.std_log_mpk
    @printf "  entry thresholds a*(z)       : %s\n" join((isfinite(a) ? @sprintf("%.3f", a) : "never" for a in pat.thresholds.a_star), ", ")
end

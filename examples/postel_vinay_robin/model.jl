######################################################################
# Postel-Vinay and Robin (2002) — wages set by competing employers     #
######################################################################
#
# A worker employed at a firm of productivity `p` is paid a wage that depends on `p` and on `q`, the
# productivity of the best rival employer that has bid for it. When an outside offer from a firm
# `p'` arrives, the incumbent and the poacher bid in a Bertrand auction:
#   p' > p       — the worker moves to `p'`, and its old employer becomes the rival: (p, q) → (p', p);
#   q < p' ≤ p   — the worker stays and its wage rises to beat the bid:            (p, q) → (p, p');
#   p' ≤ q       — nothing changes.
# Wages therefore rise through counteroffers as well as through job moves. Unemployment is the
# bottom level `b` of both axes; a firm hiring from unemployment faces unemployment as the rival.
#
# The mobility is the auction's outcome, not a choice the worker weighs: the wage rule makes the
# worker indifferent at every bid, so the household block values the job ladder by transitions.
# The wage schedule `φ[p, q]` is the caller's, handed in through `env` as plain data like a price;
# `steady_state.jl` sets it by an outer fixed point so that every worker's value equals its rival's
# value with full surplus, `V(p, q) = V(q, q)`.
#
# Household block, time order:
#
#     Flow ∘ Discount ∘ Separation ∘ Reset ∘ Offer ∘ Rival ∘ Move ∘ Forget
#
# `Flow`       — `UtilityStage`: the wage `env.φ[p, q]`, `b` when unemployed (risk neutral).
# `Discount`   — `TimeDiscountingStage(β)`.
# `Separation` — `MarkovStage(:p)`: an employed worker falls to `b` with probability `δ`.
# `Reset`      — `MarkovStage(:q)`: an unemployed worker's rival is unemployment itself.
# `Offer`      — `MarkovStage(:offer)` growing an auxiliary axis from (none) to (none, p_1 … p_K):
#                an outside bid from a firm drawn from `F`, with probability `λ0` or `λ1`.
# `Rival`      — `MarkovStage(:q)`: `q ← max(q, min(p, p'))`.
# `Move`       — `MarkovStage(:p)`: `p ← max(p, p')`.
# `Forget`     — `ForgetfulSumStage(:offer)`.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct PVRParams
    β       :: Float64 = 0.95           # discount factor
    b       :: Float64 = 0.40           # flow income when unemployed
    δ       :: Float64 = 0.05           # separation probability
    λ0      :: Float64 = 0.45           # offer probability when unemployed
    λ1      :: Float64 = 0.05           # offer probability when employed
    offer_μ :: Float64 = 0.0            # firm productivity, log-normal: location
    offer_s :: Float64 = 0.30           # firm productivity, log-normal: log-scale
    N_p     :: Int     = 20
    p_lo    :: Float64 = 0.50
    p_hi    :: Float64 = 2.00
end

Base.Broadcast.broadcastable(p::PVRParams) = Ref(p)

const pvr_params = PVRParams()


# The productivity ladder, the wage rule and the transitions as plain data #
#--------------------------------------------------------------------------#

"Firm productivities and their sampling probabilities `f` under a log-normal `F`."
function productivity_grid(par = pvr_params)
    ps   = collect(range(par.p_lo, par.p_hi; length = par.N_p))
    dens = @. exp(-(log(ps) - par.offer_μ)^2 / (2 * par.offer_s^2)) / ps
    return (ps, dens ./ sum(dens))
end

"The levels of both the `:p` and `:q` axes: unemployment `b` at the bottom, then the firms."
ladder(par = pvr_params) = [par.b; first(productivity_grid(par))]

"Value of unemployment, `U = b/(1−β)`."
unemployment_value(par = pvr_params) = par.b / (1 - par.β)

"Value of being paid productivity `x` at a firm of productivity `x`, `Ŵ(x) = (x + βδU)/(1 − β(1−δ))`."
full_value(x, par = pvr_params) = (x + par.β * par.δ * unemployment_value(par)) / (1 - par.β * (1 - par.δ))

"Whether the ladder reaches `(p, q)`: unemployment facing itself, or a firm facing a rival no better than it."
reachable(p, q, b) = (p == b && q == b) || (p != b && q <= p)

"The starting wage schedule `φ[p, q]` on the ladder: every worker paid its rival's productivity."
initial_wages(par = pvr_params) = [reachable(p, q, par.b) ? q : 0.0 for p in ladder(par), q in ladder(par)]

"The caller's environment at wage schedule `φ[p, q]`."
pvr_env(φ) = (; φ)

"Column-stochastic `K[to, from]` sending each level `from` to the level `dest(levels[from])`."
function move_matrix(dest, levels)
    n = length(levels)
    return [levels[to] == dest(levels[from]) ? 1.0 : 0.0 for to in 1:n, from in 1:n]
end

"Separation `K[to, from]` on `:p`: every firm level falls to unemployment (level 1) with probability `δ`."
separation_matrix(levels, δ) =
    [to == 1 ? (from == 1 ? 1.0 : δ) : (to == from ? 1 - δ : 0.0) for to in eachindex(levels), from in eachindex(levels)]

"Offer draw `K[offer, none]`: no bid with probability `1−λ`, else firm `k` with probability `λ·f_k`."
offer_column(λ, f) = reshape([1 - λ; λ .* f], :, 1)

"The `:offer` coordinate of holding no bid, below every productivity."
const NO_OFFER = -1.0


# Household block #
#-----------------#

"""
Build the Postel-Vinay–Robin worker block
`UtilityStage ∘ TimeDiscountingStage ∘ MarkovStage(:p) ∘ MarkovStage(:q) ∘ MarkovStage(:offer) ∘ MarkovStage(:q) ∘ MarkovStage(:p) ∘ ForgetfulSumStage(:offer)`,
with unemployment, the wage bill and the output of the employed attached. The wage is read from
`env.φ`, indexed by the rungs of `p` and `q` on the ladder.
"""
function pvr_household(par = pvr_params)
    ps, f  = productivity_grid(par)
    levels = ladder(par)
    b      = par.b
    rung(x) = findfirst(==(x), levels)
    base   = (:p => Discrete(levels), :q => Discrete(levels))
    layout = GriddedLayout(base..., :offer => Discrete([NO_OFFER]))
    full   = GriddedLayout(base..., :offer => Discrete([NO_OFFER; ps]))

    flow       = UtilityStage(layout; utility = (; p, q, env) -> env.φ[rung(p), rung(q)])
    discount   = TimeDiscountingStage(layout; β = par.β)
    separation = MarkovStage(layout; axis = :p, transition_matrix = separation_matrix(levels, par.δ))
    reset      = MarkovStage(layout; axis = :q,
                             transition_matrix = (; p) -> move_matrix(q -> p == b ? b : q, levels))
    offer      = MarkovStage(layout, full; axis = :offer,
                             transition_matrix = (; p) -> offer_column(p == b ? par.λ0 : par.λ1, f))
    rival      = MarkovStage(full; axis = :q,
                             transition_matrix = (; p, offer) -> move_matrix(q -> max(q, min(p, offer)), levels))
    move       = MarkovStage(full; axis = :p,
                             transition_matrix = (; offer) -> move_matrix(p -> max(p, offer), levels))
    forget     = ForgetfulSumStage(full; axis = :offer)

    hh = flow ∘ discount ∘ separation ∘ reset ∘ offer ∘ rival ∘ move ∘ forget
    return with_moments(hh;
        unemployment = at_start((; p) -> p == b ? 1.0 : 0.0),
        wage_bill    = at_start((; p, q, env) -> p == b ? 0.0 : env.φ[rung(p), rung(q)]),
        output       = at_start((; p) -> p == b ? 0.0 : p),
        move_mass    = at_start((; p) ->
            p == b ? 0.0 : (1 - par.δ) * par.λ1 * sum((f[k] for (k, pk) in enumerate(ps) if pk > p); init = 0.0)),
        raise_mass   = at_start((; p, q) ->
            (p == b || q > p) ? 0.0 : (1 - par.δ) * par.λ1 * sum((f[k] for (k, pk) in enumerate(ps) if q < pk <= p); init = 0.0)),
        cut_mass     = at_start((; p, q, env) -> begin
            (p == b || q > p) && return 0.0
            ip, iq = rung(p), rung(q)
            (1 - par.δ) * par.λ1 * sum((f[k] for (k, pk) in enumerate(ps) if pk > p && env.φ[k + 1, ip] < env.φ[ip, iq]); init = 0.0)
        end))
end

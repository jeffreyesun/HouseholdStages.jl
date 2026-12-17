###########################################################################
# Maćkowiak and Wiederholt (2009), "Optimal Sticky Prices under Rational  #
# Inattention" — the white-noise case of its Section 5                    #
###########################################################################

# A firm sets its price p = p^A + p^I, a response to aggregate conditions plus a response to
# idiosyncratic ones, against the profit-maximising price p* = Δ + z. Δ = p + α·(q − p) is the
# profit-maximising response to aggregate conditions, q nominal aggregate demand, p the price
# level and α = π̂₁₃/|π̂₁₁| the degree of real rigidity; z is the idiosyncratic component, with
# π̂₁₄/|π̂₁₁| normalised to one. Profit losses are (B/2)·(p − p*)². In the white-noise case q and z
# are i.i.d. Gaussian, the price level is p = ζ·q, and the firm chooses one signal on each of Δ
# and z, "true state plus white noise error", subject to one information-flow budget
#
#     κ₁ + κ₂ ≤ κ,     κₖ = ½·log₂(prior variance / posterior variance)   (bits per period).
#
# Each price response is the conditional expectation, so its error e = E[x | s] − x is Gaussian
# with mean zero and the posterior variance, whatever x turned out to be, and the expected loss is
# (B/2)·(σ_{A|s}² + σ_{I|s}²): the paper's (34)–(35). The block's two continuous axes are those two
# errors. Since q and z are white noise, last period's information says nothing about this
# period's conditions, and each period starts from a zero mean error and draws its error afresh.
#
# The budget is a constraint across the two signals. Its Lagrangian is separable: at a shadow
# price μ of a bit, each signal's precision solves its own problem, choosing the posterior sd θ
# against the mutual-information cost μ·log₂(θ_prior/θ). That cost is infinite at perfect
# attention, zero at no attention (θ = θ_prior), and makes every `MeanPreservingSpreadStage` here
# the paper's choice of a signal. The loss is convex and the cost convex in θ, so the split that
# meets the budget at the right μ is the constrained optimum. `steady_state.jl` finds that μ as an
# outer loop prices a market, and around it the paper's equilibrium price level ζ.
#
# The within-period problem, in time order:
#
#     Forget ∘ Forget ∘ AttendAggregate ∘ AttendIdiosyncratic ∘ Profit ∘ Discount
#
#   Forget              — `WealthChangeStage` on each error axis: the new period's white-noise
#                         conditions make the old error irrelevant, so it starts at zero.
#   AttendAggregate     — `MeanPreservingSpreadStage` on `:agg_error`: the posterior sd of Δ,
#                         θ ∈ (0, σ_Δ], at cost μ·log₂(σ_Δ/θ).
#   AttendIdiosyncratic — `MeanPreservingSpreadStage` on `:idio_error`: the posterior sd of z,
#                         θ ∈ (0, σ_z], at cost μ·log₂(σ_z/θ).
#   Profit              — `UtilityStage`: the loss −(B/2)·(e_A + e_I)².
#   Discount            — `TimeDiscountingStage(β)`. White noise links no period to the next, so
#                         the choice is the same at every β; β = 0 makes V one period's expected
#                         loss and lets value iteration settle in two sweeps.
#
# The signals are chosen before the period's conditions are seen, and every firm faces the same
# problem, so every firm's mass sits at zero error when it chooses: the choice is the paper's one
# allocation of attention, not a choice contingent on an error the firm does not observe.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct MW2009Params
    α   :: Float64 = 0.15      # real rigidity π̂₁₃/|π̂₁₁|, the paper's benchmark
    σ_q :: Float64 = 0.025     # sd of nominal aggregate demand, white noise (paper §8.1)
    σ_z :: Float64 = 0.25      # sd of the idiosyncratic component of p*, ten times σ_q as in the benchmark
    κ   :: Float64 = 7.0       # information flow, bits per period
    B   :: Float64 = 1.0       # loss curvature |π̂₁₁|; scales μ only
    β   :: Float64 = 0.0       # nothing links periods, so any β leaves the choice as it is; 0 solves one period

    N_agg   :: Int     = 61    # nodes on each error axis, odd so zero is a node
    N_idio  :: Int     = 61
    stretch :: Float64 = 6.0   # sinh spacing: nodes crowd near zero error, where the posterior sd lies
end

Base.Broadcast.broadcastable(p::MW2009Params) = Ref(p)

const mw2009_params = MW2009Params()


# Error grids #
#-------------#

"`n` nodes on `[−4σ, 4σ]`, sinh-spaced so they crowd near zero."
error_axis(σ, n, stretch) = GriddedContinuous(4σ .* sinh.(stretch .* range(-1, 1; length=n)) ./ sinh(stretch))

"The sd of the profit-maximising response to aggregate conditions, `σ_Δ = (ζ + α·(1 − ζ))·σ_q`, at the price level `p = ζ·q`."
σ_Δ(ζ, p = mw2009_params) = (ζ + p.α * (1 - ζ)) * p.σ_q


# Firm chain assembly #
#---------------------#

"""
One signal's choice on `axis`: the posterior sd `θ ∈ (0, σ]` against the mutual-information cost
`μ·log₂(σ/θ)`, the shadow price `μ` read from `env`. Attaches the bits the signal uses, `log₂(σ/θ*)`
over the firms choosing it, as `bits`.
"""
attention(layout, axis, σ, bits) =
    with_moments(MeanPreservingSpreadStage(layout; axis, θ_max=σ, cost=(θ; env) -> env.μ * log2(σ / θ));
                 NamedTuple{(bits,)}((at_start((; cell) -> log2(σ / cell.θstar)),))...)

"""
Build the Maćkowiak–Wiederholt firm block `Forget ∘ Forget ∘ AttendAggregate ∘ AttendIdiosyncratic ∘
Profit ∘ Discount` over `(agg_error, idio_error)`, at the price level `p = ζ·q`, which sets the prior
sd of Δ. `env` carries the shadow price `μ` of a bit. Attaches `bits_agg` and `bits_idio`.
"""
function mw2009_firm(p = mw2009_params; ζ=1.0)
    σ_agg  = σ_Δ(ζ, p)
    layout = GriddedLayout(:agg_error  => error_axis(p.σ_q, p.N_agg, p.stretch),
                           :idio_error => error_axis(p.σ_z, p.N_idio, p.stretch))

    forget_agg  = WealthChangeStage(layout; axis=:agg_error,  wealth_post=(; agg_error) -> zero(agg_error))
    forget_idio = WealthChangeStage(layout; axis=:idio_error, wealth_post=(; idio_error) -> zero(idio_error))
    attend_agg  = attention(layout, :agg_error,  σ_agg, :bits_agg)
    attend_idio = attention(layout, :idio_error, p.σ_z, :bits_idio)
    profit      = UtilityStage(layout; utility=(; agg_error, idio_error) -> -p.B / 2 * (agg_error + idio_error)^2)
    discount    = TimeDiscountingStage(layout; β=p.β)

    return forget_agg ∘ forget_idio ∘ attend_agg ∘ attend_idio ∘ profit ∘ discount
end

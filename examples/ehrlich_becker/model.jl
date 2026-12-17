##################################################################
# Ehrlich–Becker (1972) — self-protection against a loss          #
##################################################################

# An infinitely lived household earns `y` a period and may suffer a loss `L`.
# Left alone the loss strikes with probability π0; by paying a convex effort
# cost it lowers that probability (self-protection), and its precautionary
# saving buffers the loss when it comes. Self-protection is the
# `RetentionStage` of `longevity_effort` with the loss in place of death: the
# household pays to hold its mass on the no-loss level instead of letting it
# move by the loss transition. One period is
#
#     Reset ∘ Protect ∘ Receipt ∘ ConsumptionSavings
#
# Reset              — `MarkovStage` on `:loss`, sending every cell back to `:none`.
# Protect            — `RetentionStage` on `:loss`: kept on `:none` with weight θ,
#                      otherwise moved by the exit kernel, which strikes with
#                      probability π0; the loss probability is (1 − θ)·π0, bought
#                      at effort cost θ²/(2κ) in utils.
# Receipt            — `WealthChangeStage`, (1+r)·a + y − L·1{loss}.
# ConsumptionSavings — `ConsumptionSavingsStage`, CRRA.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct EBParams
    β     :: Float64 = 0.95
    σ     :: Float64 = 2.0
    r     :: Float64 = 0.03
    y     :: Float64 = 1.0              # income a period
    L     :: Float64 = 0.5              # size of the loss
    π0    :: Float64 = 0.3              # loss probability with no protection
    κ     :: Float64 = 2.0              # effort cost θ²/(2κ): larger κ, cheaper protection
    N_w   :: Int     = 100
    w_max :: Float64 = 30.0
end

Base.Broadcast.broadcastable(p::EBParams) = Ref(p)

const eb_params = EBParams()


# Loss transitions as plain data #
#--------------------------------#

"Column-stochastic `[after, before]` on `[:none, :loss]`: every cell returns to `:none`."
reset_kernel() = [1.0 1.0;
                  0.0 0.0]

"Column-stochastic exit kernel on `[:none, :loss]`: from `:none` the loss strikes with probability π0."
loss_kernel(p=eb_params) = [1 - p.π0 0.0;
                            p.π0     1.0]


# Household block #
#-----------------#

"""
The Ehrlich–Becker household block `Reset ∘ Protect ∘ Receipt ∘ ConsumptionSavings` on `(wealth,
loss)`, with mean wealth, the loss rate, and the protection effort θ (overall and by wealth) attached.
"""
function eb_household(p=eb_params)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :loss   => Discrete([:none, :loss]),
    )

    reset   = MarkovStage(layout; axis = :loss, transition_matrix = reset_kernel())
    protect = with_moments(RetentionStage(layout; axis = :loss, exit_kernel = loss_kernel(p), cost_scale = inv(p.κ));
                           θ           = at_start((; cell) -> cell.θstar),
                           θ_by_wealth = at_start((; cell) -> cell.θstar; by = :wealth),
                           mass_by_wealth = at_start(1.0; by = :wealth),
                           loss_rate   = at_end((; loss) -> loss == :loss ? 1.0 : 0.0))
    receipt = WealthChangeStage(layout; wealth_post = (; wealth, loss, env) -> (1 + env.r) * wealth + p.y - (loss == :loss ? p.L : 0.0))
    savings = ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)))

    return moments_at_end(reset ∘ protect ∘ receipt ∘ savings; A = :wealth)
end

"The exogenous environment: the interest rate."
eb_env(p=eb_params) = (; p.r)

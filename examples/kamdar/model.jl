###########################################################################
# Kamdar (2019), "The Inattentive Consumer: Sentiment and Expectations"  #
###########################################################################

# The paper's dynamic consumer (its Section 5). Two aggregate fundamentals, labor-market slackness θ
# and the price level p, follow independent AR(1)s. The consumer is paid 1/Θ per unit of labor and
# sees neither. Each quarter it receives one signal S = θ + h·p + ε, commits its labor supply, and
# consumes what its earnings buy, so the budget holds at the true θ and p. Under full information it
# would supply l* = ω(θ + p); it supplies E[l* | its signals], losing (l* − l)². The signal's weight h
# and noise variance σ²_ε are chosen once, to minimise the expected loss plus λ times the information
# flow ½·log₂(1 + h'Σ₁h/σ²_ε) bits, Σ₁ the one-step prior. Because the signal is one-dimensional, the
# consumer cannot tell a slack labor market from high prices: its beliefs about the two move together
# though the fundamentals do not, the paper's sentiment.
#
# Values under beliefs, mass under the truth. Given its signals, the consumer's posterior is
# N(x̂, Σ): x̂ = (θ̂, p̂) its Kalman posterior mean and Σ a constant. x̂ is a Markov process of its own,
# x̂ₜ = A·x̂ₜ₋₁ + K·vₜ, driven by the signal's innovation v, white noise of known variance: the filter's
# innovations representation. The block carries x̂ on one belief axis and the true θ and p on two more,
# `:slack` and `:price`.
# After labor is chosen, nature draws θ and then p from the posterior given x̂. That draw is the truth's
# law: given everything the consumer has seen, the fundamentals are distributed as its posterior, so
# every column of the draw is the exact posterior given the chosen signal. Backward, the draw takes
# the expectation of V under the posterior, so labor reads only x̂. No later redraw is needed.
#
# One pass is one quarter, in time order:
#
#     Learn ∘ Work ∘ Slackness ∘ Price ∘ Loss ∘ Discount
#
#   Learn     — `MarkovStage` on `:belief`: the quarter's signal moves the posterior mean.
#   Work      — `ArgmaxStage` on `:labor`: any labor, at no cost; V reaching it is the expected loss.
#   Slackness — `MarkovStage` on `:slack`: θ drawn from the posterior given the belief.
#   Price     — `MarkovStage` on `:price`: p drawn from the posterior given the belief and θ.
#   Loss      — `UtilityStage`: −(ω(θ + p) − labor)².
#   Discount  — `TimeDiscountingStage`, β = 0: no choice in the block looks past the quarter.
#
# The signal is an input. `steady_state.jl` chooses it as the paper does, by minimising the block's
# expected loss plus the information cost over (h, σ²_ε), one block solve for each.

using HouseholdStages
using LinearAlgebra


# Parameters #
#------------#

# The fundamentals' AR(1)s and the labor weights are the paper's calibration (its Section 5.4), with
# unit innovations; λ = 1 is its baseline. The signal's defaults are the optimum at λ = 1.
@kwdef struct KamdarParams
    φθ       :: Float64 = 0.715     # persistence of slackness
    φp       :: Float64 = 0.813     # persistence of the price level
    ω        :: Float64 = 0.7       # weight of each fundamental in optimal labor, û₁₂/|û₁₁| = û₁₃/|û₁₁|
    λ        :: Float64 = 1.0       # cost of a bit
    h        :: Float64 = 1.04      # signal weight on p, its weight on θ normalised to one
    σ2ε      :: Float64 = 1.974     # signal noise variance
    N_major  :: Int     = 31        # belief nodes along the belief's long principal axis
    N_minor  :: Int     = 5         # and along its short one
    N_state  :: Int     = 17        # nodes for each of θ and p
    N_labor  :: Int     = 31
    N_innov  :: Int     = 7         # Gauss–Hermite nodes for the signal's innovation
    width    :: Float64 = 3.5       # grids span ± width standard deviations
end

Base.Broadcast.broadcastable(p::KamdarParams) = Ref(p)

const kamdar_params = KamdarParams()


# The consumer's filter #
#-----------------------#

"The fundamentals' transition A and their stationary variances Γ, innovations of unit variance."
fundamentals(p) = (; A=Diagonal([p.φθ, p.φp]), Γ=Diagonal(1 ./ (1 .- [p.φθ, p.φp] .^ 2)))

"""
The consumer's steady-state Kalman filter for S = θ + h·p + ε: the one-step prior Σ₁, the posterior
Σ, the gain K, the innovation's standard deviation and the bits the signal carries each quarter.
"""
function kalman(p)
    (; A) = fundamentals(p)
    H = [1.0, p.h]
    update(Σ1) = Σ1 - Σ1 * H * H' * Σ1 / (H' * Σ1 * H + p.σ2ε)
    Σ1 = Matrix(1.0I, 2, 2)
    while true
        Σ1_next = A * update(Σ1) * A' + I
        maximum(abs, Σ1_next - Σ1) < 1e-14 && break
        Σ1 = Σ1_next
    end
    s2 = H' * Σ1 * H + p.σ2ε
    return (; Σ1, Σ=update(Σ1), K=Σ1 * H / s2, σv=sqrt(s2), bits=log2(s2 / p.σ2ε) / 2)
end

"Gauss–Hermite nodes and weights for a standard normal, by Golub–Welsch."
function gauss_hermite(n)
    (; values, vectors) = eigen(SymTridiagonal(zeros(n), sqrt.(1.0:n-1)))
    return values, vectors[1, :] .^ 2
end


# The belief grid #
#-----------------#

"""
The belief grid: nodes on the principal axes of the posterior mean's stationary variance Γ − Σ, wide
along the axis the signal moves and narrow across it, and each node's x̂ = (θ̂, p̂).
"""
function belief_grid(p, f)
    (; values, vectors) = eigen(Symmetric(fundamentals(p).Γ - f.Σ))
    sd = sqrt.(max.(values, 1e-12))
    u = [collect(range(-p.width * sd[k], p.width * sd[k]; length=n)) for (k, n) in ((1, p.N_minor), (2, p.N_major))]
    x̂ = vec([vectors * [a, b] for a in u[1], b in u[2]])
    return (; R=vectors, u, x̂)
end

"The lower bracketing index of `x` on the sorted `grid` and the weight on the node above, clamped to the ends."
function bracket(grid, x)
    x = clamp(x, first(grid), last(grid))
    i = min(searchsortedlast(grid, x), length(grid) - 1)
    return i, (x - grid[i]) / (grid[i+1] - grid[i])
end

"Add mass `w` at the posterior mean `x̂` to the column `col`, split bilinearly over the four nodes around it."
function spread!(col, w, g, x̂)
    u = g.R' * x̂
    (i, a), (j, b) = bracket(g.u[1], u[1]), bracket(g.u[2], u[2])
    n = length(g.u[1])
    for (di, wi) in ((0, 1 - a), (1, a)), (dj, wj) in ((0, 1 - b), (1, b))
        col[(i + di) + (j + dj - 1) * n] += w * wi * wj
    end
    return col
end

"""
The `[to, from]` transition of the belief: from each node the posterior mean moves to A·x̂ + K·v, the
innovation v on Gauss–Hermite nodes, each landing split over its four neighbouring nodes.
"""
function learning_matrix(p, f, g)
    (; A) = fundamentals(p)
    z, w = gauss_hermite(p.N_innov)
    T = zeros(length(g.x̂), length(g.x̂))
    for from in eachindex(g.x̂), q in eachindex(z)
        spread!(view(T, :, from), w[q], g, A * g.x̂[from] + f.K * f.σv * z[q])
    end
    return T
end


# The truth given the belief #
#----------------------------#

"Normal weights on `grid` at mean `μ` and variance `v`, normalised to sum to one."
normal_on(grid, μ, v) = (w = exp.(-(grid .- μ) .^ 2 ./ (2v)); w ./ sum(w))

"The `[to, from]` matrix moving every level to the distribution `col`."
redraw(col) = repeat(col, 1, length(col))

"The posterior of θ given the belief, and of p given the belief and θ."
posterior_θ(x̂, f, θgrid) = normal_on(θgrid, x̂[1], f.Σ[1, 1])
posterior_p(x̂, θ, f, pgrid) =
    normal_on(pgrid, x̂[2] + f.Σ[1, 2] / f.Σ[1, 1] * (θ - x̂[1]), f.Σ[2, 2] - f.Σ[1, 2]^2 / f.Σ[1, 1])


# Consumer block assembly #
#-------------------------#

"""
Build the Kamdar consumer block over `(belief, labor, slack, price)`, one pass a quarter, at the signal
in `p`. Attaches the expected squared labor error, the second moments of the fundamentals, of the
beliefs and between them, and the mean belief, all over the distribution leaving the quarter.
"""
function kamdar_household(p=kamdar_params)
    f = kalman(p)
    g = belief_grid(p, f)
    (; Γ) = fundamentals(p)
    θgrid, pgrid = (collect(range(-p.width * s, p.width * s; length=p.N_state)) for s in sqrt.(diag(Γ)))
    sd_l = p.ω * sqrt(sum(Γ - f.Σ))
    layout = GriddedLayout(
        :belief => Discrete(collect(eachindex(g.x̂))),
        :labor  => Discrete(collect(range(-p.width * sd_l, p.width * sd_l; length=p.N_labor))),
        :slack  => Discrete(θgrid),
        :price  => Discrete(pgrid),
    )
    θ̂(b) = g.x̂[b][1]
    p̂(b) = g.x̂[b][2]
    l_star(slack, price) = p.ω * (slack + price)

    learn = MarkovStage(layout; axis=:belief, transition_matrix=learning_matrix(p, f, g))
    work  = ArgmaxStage(layout; axis=:labor, reward=zeros(p.N_labor, p.N_labor))
    draw_slack = MarkovStage(layout; axis=:slack,
        transition_matrix=(; belief) -> redraw(posterior_θ(g.x̂[belief], f, θgrid)))
    draw_price = MarkovStage(layout; axis=:price,
        transition_matrix=(; belief, slack) -> redraw(posterior_p(g.x̂[belief], slack, f, pgrid)))
    loss     = UtilityStage(layout; utility=(; labor, slack, price) -> -(l_star(slack, price) - labor)^2)
    discount = TimeDiscountingStage(layout; β=0.0)

    return with_moments(learn ∘ work ∘ draw_slack ∘ draw_price ∘ loss ∘ discount;
        labor_gap2=at_end((; labor, slack, price) -> (l_star(slack, price) - labor)^2),
        θθ=at_end((; slack) -> slack^2), pp=at_end((; price) -> price^2),
        θp=at_end((; slack, price) -> slack * price),
        θ̂θ̂=at_end((; belief) -> θ̂(belief)^2), p̂p̂=at_end((; belief) -> p̂(belief)^2),
        θ̂p̂=at_end((; belief) -> θ̂(belief) * p̂(belief)),
        θ̂θ=at_end((; belief, slack) -> θ̂(belief) * slack), θ̂p=at_end((; belief, price) -> θ̂(belief) * price),
        p̂θ=at_end((; belief, slack) -> p̂(belief) * slack), p̂p=at_end((; belief, price) -> p̂(belief) * price),
        mean_θ̂=at_end((; belief) -> θ̂(belief)), mean_p̂=at_end((; belief) -> p̂(belief)))
end

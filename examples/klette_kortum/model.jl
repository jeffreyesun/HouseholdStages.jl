##########################################################################
# Klette and Kortum (2004) — firms as collections of product lines        #
##########################################################################

# A firm is its number of product lines `n`, each earning a profit `π` a period. Research buys the
# probability `θ` that the firm adds a line this period, at a cost `(c/n)·θ²/2` that is homogeneous
# in research and size, so a firm's innovation probability is proportional to its size. Each line is
# lost to a competitor's innovation with probability `μ`, independently; a firm that loses its last
# line exits. New firms enter with one line. Firm growth is therefore independent of size on
# average, and the size distribution is skewed, most firms holding one or two lines.
#
# Firm block, in time order:
#
#   Profit ∘ Research ∘ Discount ∘ Destruction ∘ Entry

using HouseholdStages


# Parameters #
#------------#

@kwdef struct KletteKortumParams
    β     :: Float64 = 0.95
    π     :: Float64 = 1.0                       # profit per product line
    μ     :: Float64 = 0.08                      # probability a line is lost to creative destruction
    c     :: Float64 = 150.0                     # research cost scale: (c/n)·θ²/2
    N_max :: Int     = 25                        # largest firm on the grid
end

Base.Broadcast.broadcastable(p::KletteKortumParams) = Ref(p)

const klette_kortum_params = KletteKortumParams()


# Line dynamics #
#---------------#

"`[after, before]` matrix moving a firm up one line, the largest firm on the grid staying where it is."
function add_line_matrix(N)
    K = zeros(N, N)
    for n in 1:N
        K[min(n + 1, N), n] = 1.0
    end
    return K
end

"""
`[after, before]` matrix of creative destruction: each of a firm's `n` lines survives with
probability `1 − μ`, independently. A firm left with no lines exits, so column `n` sums to `1 − μⁿ`.
"""
destruction_matrix(N, μ) =
    [n′ <= n ? binomial(n, n′) * (1 - μ)^n′ * μ^(n - n′) : 0.0 for n′ in 1:N, n in 1:N]


# Firm chain assembly #
#---------------------#

"""
Build the Klette–Kortum firm block. Entrants arrive at one line with the mass `env.entry`. The
research stage carries mass and the chosen innovation probability by size; the block carries mass and
lines by size at the end of the period.
"""
function klette_kortum_firm(p = klette_kortum_params)
    layout = GriddedLayout(:lines => Discrete(collect(1:p.N_max)))

    profit   = UtilityStage(layout; utility = (; lines) -> p.π * lines)
    research = with_moments(
        MixingStage(layout; axis = :lines, cost_scale = (; lines) -> p.c / lines,
                    K_A = add_line_matrix(p.N_max), K_B = [n′ == n ? 1.0 : 0.0 for n′ in 1:p.N_max, n in 1:p.N_max]);
        firms_in    = at_start(1.0; by = :lines),
        innovations = at_start((; cell) -> cell.θstar; by = :lines))
    discount = TimeDiscountingStage(layout; β = p.β)
    destroy  = MarkovStage(layout; axis = :lines, transition_matrix = destruction_matrix(p.N_max, p.μ))
    entry    = EntryStage(layout; entry = (; lines, env) -> lines == 1 ? env.entry : 0.0)

    firm = profit ∘ research ∘ discount ∘ destroy ∘ entry
    return with_moments(firm;
        firms = at_end(1.0;    by = :lines),
        lines = at_end(:lines))
end

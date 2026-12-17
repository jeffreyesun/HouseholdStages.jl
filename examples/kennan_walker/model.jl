###########################################################################
# Kennan and Walker (2011), "The Effect of Expected Income on Individual  #
# Migration Decisions"                                                     #
###########################################################################

# A young worker lives in one of J states and each year chooses where to live next year, under
# Gumbel payoff shocks. Its flow payoff is income at the current location, a climate amenity and a
# premium for living in its home state; a move pays a cost falling with distance, adjacency, the
# destination's population and a return to the previous location, and rising with age. Income is
# the state's mean wage plus a permanent location match υ, which the worker learns only by living
# there, so migration is search: a worker with a bad draw moves on to draw again, or goes back.
#
# Information. The worker remembers the match in its current and previous locations (the paper's
# M = 2). Moving to any other location draws a fresh match from its three-point uniform prior, the
# paper's transition in §4.5. That draw is both the worker's belief and nature's distribution: a
# match the worker has not seen has steered no choice, so the population arriving anywhere holds
# matches in prior proportions. One kernel serves V and Λ, and no hidden match is carried.
#
# Memory sits in two slots, A and B, each a location and its match, with `:at` naming the occupied
# one. Staying changes nothing, returning flips `:at`, and a move to a new location overwrites the
# other slot and flips. No two axes are ever swapped, so each update is a `MarkovStage` on one axis.
# A never-moved worker has both slots at home.
#
# One chain is one year, in time order:
#
#     Earn ∘ Migrate ∘ DrawA ∘ DrawB ∘ FillA ∘ FillB ∘ Flip ∘ Forget ∘ Discount ∘ Age ∘ Enter
#
#   Earn      — `UtilityStage`: income, climate and the home premium at the current location.
#   Migrate   — `MigrationStage` on `:dest`: logit choice of next year's location, paying Δ.
#   Draw      — `MarkovStage`s on `:υA`, `:υB`: a move to a new location draws its match in the
#               slot about to be overwritten.
#   Fill      — `MarkovStage`s on `:locA`, `:locB`: that slot takes the destination.
#   Flip      — `MarkovStage` on `:at`: a mover now lives in the other slot.
#   Forget    — `ForgetfulSumStage(:dest)`: the destination has been absorbed into the slots.
#   Discount  — `TimeDiscountingStage(β)`.
#   Age       — `AdvanceAgeStage`: the oldest leave after their last choice (v = 0 at T + 1).
#   Enter     — `EntryStage`: a cohort at age 20, at home with its match drawn.
#
# Mean wages are an input: partial equilibrium, as in the paper.

using HouseholdStages


# Parameters #
#------------#

# Utility and moving cost: Table II, column 1 (income and no location match in preferences, the
# paper's base model). Five states at the quantiles of Table III's state means; their centroids,
# populations (1990, millions) and cooling degree-days (thousands) are approximate.
@kwdef struct KennanWalkerParams
    states     :: Vector{Symbol}  = [:WV, :OK, :MO, :RI, :MD]
    mean_wage  :: Vector{Float64} = [12_698, 14_530, 16_978, 19_276, 22_229]  # 2010 dollars, Table III
    centroid   :: Vector{NTuple{2,Float64}} = [(38.8, -80.8), (35.6, -97.2), (38.4, -92.2), (41.8, -71.5), (39.2, -76.8)]
    adjacent   :: Vector{NTuple{2,Symbol}}  = [(:WV, :MD), (:OK, :MO)]
    population :: Vector{Float64} = [1.79, 3.15, 5.12, 1.00, 4.78]
    cooling    :: Vector{Float64} = [0.9, 1.9, 1.4, 0.6, 1.1]

    match         :: Float64 = 0.384     # σ_υ: the match is −υ, 0 or +υ with probability 1/3 each
    match_dollars :: Float64 = 8_366     # the same match in 2010 dollars, Table III: fixes the wage unit

    α0      :: Float64 = 0.312           # income
    α_home  :: Float64 = 0.331           # home premium
    α_cool  :: Float64 = 0.055           # per thousand cooling degree-days
    γ0      :: Float64 = 4.790           # disutility of moving, mover type
    γ_dist  :: Float64 = 0.265           # per thousand miles
    γ_adj   :: Float64 = 0.808           # adjacent state
    γ_prev  :: Float64 = 2.757           # previous location
    γ_age   :: Float64 = 0.055           # per year of age
    γ_pop   :: Float64 = 0.653           # per ten million residents of the destination
    stayer_share :: Float64 = 0.510      # the type for whom moving is prohibitive

    β         :: Float64 = 0.95
    first_age :: Int     = 20
    N_age     :: Int     = 40            # T = 40
end

Base.Broadcast.broadcastable(p::KennanWalkerParams) = Ref(p)

const kennan_walker_params = KennanWalkerParams()


# Locations #
#-----------#

"The index of state `s`."
index(s, p = kennan_walker_params) = findfirst(==(s), p.states)

"Dollars in the paper's wage unit, the one α0 multiplies."
wage_units(dollars, p = kennan_walker_params) = dollars * p.match / p.match_dollars

"Great-circle distance in thousands of miles between two (latitude, longitude) points."
function great_circle(a, b)
    φ1, λ1, φ2, λ2 = deg2rad.((a..., b...))
    h = sin((φ2 - φ1) / 2)^2 + cos(φ1) * cos(φ2) * sin((λ2 - λ1) / 2)^2
    return 2 * 3.959 * asin(sqrt(h))
end

"Whether states `s` and `t` share a border."
adjacent(s, t, p = kennan_walker_params) = (s, t) in p.adjacent || (t, s) in p.adjacent

"The three match levels, −υ, 0 and +υ."
match_levels(p = kennan_walker_params) = [-p.match, 0.0, p.match]


# Memory slots #
#--------------#

"The location, and the match, in the occupied slot."
here(at, a, b) = at == :A ? a : b

"The location, and the match, in the other slot: the previous one, or home again if never moved."
there(at, a, b) = at == :A ? b : a

"Whether `dest` is a location the worker holds no memory of."
is_new(dest, locA, locB) = dest != locA && dest != locB

"The `[to, from]` matrix on a match slot: a fresh prior draw if `fresh`, else unchanged."
draw_match(fresh, n) = fresh ? fill(1 / n, n, n) : float.(1:n .== (1:n)')

"""
The `[to, from]` matrix on one slot's location when it is the empty slot (`empty`) and the other
holds `other`: a move to a new `dest` writes `dest` into it; otherwise it keeps its location.
"""
function fill_slot(empty, dest, other, p = kennan_walker_params)
    J = length(p.states)
    takes(s) = empty && dest != s && dest != other
    return [Float64(to == (takes(s) ? index(dest, p) : i)) for to in 1:J, (i, s) in enumerate(p.states)]
end

"The `[to, from]` matrix on `:at` over (A, B): a worker whose slot is not `dest` has moved."
flip(dest, locA, locB) = Float64[dest == locA  dest != locB;
                                 dest != locA  dest == locB]


# Payoffs #
#---------#

"The flow payoff at location `s` with match `υ`: income at the mean wage `μ`, climate and the home premium."
flow_utility(s, υ, home, μ, p = kennan_walker_params) =
    p.α0 * (μ[index(s, p)] + υ) + p.α_cool * p.cooling[index(s, p)] + p.α_home * (s == home)

"""
The `[dest, 1]` cost of moving from `s`, whose previous location is `prev`, at `age`: zero to stay,
prohibitive for the stayer type, else the paper's Δ.
"""
function moving_cost(type, s, prev, age, p = kennan_walker_params)
    Δ(d) = d == s ? 0.0 : type == :stayer ? Inf :
           p.γ0 + p.γ_dist * great_circle(p.centroid[index(s, p)], p.centroid[index(d, p)]) -
           p.γ_adj * adjacent(s, d, p) - p.γ_prev * (d == prev != s) + p.γ_age * age -
           p.γ_pop * p.population[index(d, p)] / 10
    return reshape(Δ.(p.states), :, 1)
end


# Household chain assembly #
#--------------------------#

"What choosing `dest` is: `:stay`, a move `:home`, back to the `:previous` location, or `:onward`."
function move_kind(dest, home, at, locA, locB)
    dest == here(at, locA, locB) && return :stay
    dest == home && return :home
    return is_new(dest, locA, locB) ? :onward : :previous
end

"""
The migration moments, attached to the location choice: by age, the population, those at home and
the movers among each; the moves by kind; and by the occupied slot and both matches, the mover
type's population and its moves.
"""
function attach_migration_moments(migrate)
    kind    = (; dest, home, at, locA, locB) -> move_kind(dest, home, at, locA, locB)
    moved   = (; dest, home, at, locA, locB) -> Float64(kind(; dest, home, at, locA, locB) != :stay)
    at_home = (; home, at, locA, locB) -> Float64(here(at, locA, locB) == home)
    of_kind(k) = (; dest, home, at, locA, locB) -> Float64(kind(; dest, home, at, locA, locB) == k)
    return with_moments(migrate;
        alive          = at_start(1.0; by=:age),
        moved          = at_end(moved; by=:age),
        home_alive     = at_start(at_home; by=:age),
        home_moved     = at_end((; dest, home, at, locA, locB) -> moved(; dest, home, at, locA, locB) * at_home(; home, at, locA, locB); by=:age),
        to_home        = at_end(of_kind(:home)),
        to_previous    = at_end(of_kind(:previous)),
        onward         = at_end(of_kind(:onward)),
        mover_by_match = at_start((; type) -> Float64(type == :mover); by=(:at, :υA, :υB)),
        moves_by_match = at_end((; type, dest, home, at, locA, locB) -> (type == :mover) * moved(; dest, home, at, locA, locB); by=(:at, :υA, :υB)))
end

"""
Build the Kennan–Walker block over `(type, home, locA, locB, at, υA, υB, age, dest)`, one pass a year.
The population by occupied slot, both slot locations and age is attached at the end.
"""
function kennan_walker_household(p = kennan_walker_params)
    S, υ = p.states, match_levels(p)
    axes = (:type => Discrete([:mover, :stayer]), :home => Discrete(S), :locA => Discrete(S),
            :locB => Discrete(S), :at => Discrete([:A, :B]), :υA => Discrete(υ), :υB => Discrete(υ),
            :age => Discrete(collect(p.first_age:p.first_age + p.N_age - 1)))
    layout = GriddedLayout(axes..., :dest => Discrete(S[1:1]))
    full   = GriddedLayout(axes..., :dest => Discrete(S))

    earn = UtilityStage(layout;
        utility=(; home, at, locA, locB, υA, υB, env) -> flow_utility(here(at, locA, locB), here(at, υA, υB), home, env.mean_wage, p))
    migrate = MigrationStage(layout, full; axis=:dest, ε=1.0,
        migration_cost=(; type, at, locA, locB, age) -> moving_cost(type, here(at, locA, locB), there(at, locA, locB), age, p))
    draw_A = MarkovStage(full; axis=:υA, transition_matrix=(; at, dest, locA, locB) -> draw_match(at == :B && is_new(dest, locA, locB), 3))
    draw_B = MarkovStage(full; axis=:υB, transition_matrix=(; at, dest, locA, locB) -> draw_match(at == :A && is_new(dest, locA, locB), 3))
    fill_A = MarkovStage(full; axis=:locA, transition_matrix=(; at, dest, locB) -> fill_slot(at == :B, dest, locB, p))
    fill_B = MarkovStage(full; axis=:locB, transition_matrix=(; at, dest, locA) -> fill_slot(at == :A, dest, locA, p))
    move   = MarkovStage(full; axis=:at, transition_matrix=(; dest, locA, locB) -> flip(dest, locA, locB))
    forget = ForgetfulSumStage(full; axis=:dest)
    discount = TimeDiscountingStage(layout; β=p.β)
    age      = AdvanceAgeStage(layout; absorb_top=false)
    home_share = p.population ./ sum(p.population)
    enter = EntryStage(layout;
        entry=(; type, home, locA, locB, at, υB, age) ->
            age == p.first_age && locA == home && locB == home && at == :A && υB == 0.0 ?
            (type == :stayer ? p.stayer_share : 1 - p.stayer_share) * home_share[index(home, p)] / 3 / p.N_age : 0.0)

    hh = earn ∘ attach_migration_moments(migrate) ∘ draw_A ∘ draw_B ∘ fill_A ∘ fill_B ∘ move ∘ forget ∘
         discount ∘ age ∘ enter
    return with_moments(hh; population=at_end(1.0; by=(:at, :locA, :locB, :age)))
end


# Env builder #
#-------------#

"The env the chain reads: each state's mean wage in wage units, `raise` dollars added in state `s`."
kennan_walker_env(p = kennan_walker_params; s=nothing, raise=0.0) =
    (; mean_wage=wage_units.(p.mean_wage .+ raise .* (p.states .== s), p))

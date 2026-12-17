##########################################################################
# Nakamura and Steinsson (2010) — multi-sector menu costs with free resets #
##########################################################################
#
# Firms in several sectors set prices under a menu cost, one period being a month. A sector has its
# own menu cost `F`, its own volatility of the marginal-cost shock `σ_z`, and its own probability `α`
# of a free reset opportunity — the "CalvoPlus" device that lets some price changes come at no cost
# and so produces small price changes beside the large ones a menu cost alone allows. The firm block
# is `examples/menu_cost` with a free-reset draw before the keep-or-reset choice:
#
#     Shock ∘ Erosion ∘ Profit ∘ FreeDraw ∘ Reset ∘ Forget ∘ Discount
#   = MarkovStage(:z) ∘ MarkovStage(:price; down-shift) ∘ UtilityStage(profit(p, z, sector))
#     ∘ MarkovStage(:free; costly or free, by sector) ∘ ArgmaxStage(:price; keep free, reset −F[sector]
#     unless free) ∘ ForgetfulSumStage(:free) ∘ TimeDiscountingStage(β)
#
# The sector is a permanent state axis: no stage moves mass along it, and the profit, the free-reset
# draw and the reset reward each read their sector's parameters from the `sector` index. The
# marginal-cost axis carries state indices, so every sector shares one transition matrix while
# reading its own cost levels.
#
# The relative-price grid has a 1% step. Monthly inflation of 0.25% is below one step, so erosion
# moves a price down one step with probability `log(1+π)/δ` and leaves it otherwise: the expected
# erosion is the inflation rate, and the smallest price change is one 1% step.
#
# Partial equilibrium at a fixed inflation rate: the price level and monetary policy are the
# caller's.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct NSParams
    ε      :: Float64 = 4.0                        # CES demand elasticity
    D      :: Float64 = 1.0                        # demand scale
    r      :: Float64 = 1.04^(1/12) - 1            # monthly discount rate (4% a year) ⇒ β = 1/(1+r)
    π      :: Float64 = 1.03^(1/12) - 1            # monthly inflation (3% a year)
    δ      :: Float64 = 0.01                       # price-grid step, in log points
    ρ_z    :: Float64 = 0.70
    N_z    :: Int     = 5
    N_p    :: Int     = 80
    p_lo   :: Float64 = 0.95
    # Sector types: menu cost, cost-shock volatility, free-reset probability, expenditure weight.
    F      :: Vector{Float64} = [0.05, 0.03, 0.012, 0.007, 0.004, 0.0025, 0.0015, 0.0008, 0.0004]
    σ_z    :: Vector{Float64} = [0.03, 0.035, 0.04, 0.045, 0.05, 0.06, 0.07, 0.08, 0.10]
    α      :: Vector{Float64} = [0.02, 0.02, 0.025, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12]
    weight :: Vector{Float64} = [0.15, 0.13, 0.12, 0.11, 0.10, 0.10, 0.10, 0.10, 0.09]
end

Base.Broadcast.broadcastable(p::NSParams) = Ref(p)

const ns_params = NSParams()

n_sectors(p = ns_params) = length(p.F)


# Grids, erosion and profit as plain data #
#-----------------------------------------#

"""
Rouwenhorst discretization of `x' = ρ x + σ ε` into `n` states; returns `(grid, P)`
with `P` row-stochastic.
"""
function rouwenhorst(ρ::Real, σ::Real, n::Integer)
    n == 1 && return ([0.0], reshape([1.0], 1, 1))
    p = (1 + ρ) / 2
    P = [p (1 - p); (1 - p) p]
    for m in 3:n
        Pprev = P
        P = zeros(m, m)
        P[1:m-1, 1:m-1] .+= p .* Pprev
        P[1:m-1, 2:m]   .+= (1 - p) .* Pprev
        P[2:m, 1:m-1]   .+= (1 - p) .* Pprev
        P[2:m, 2:m]     .+= p .* Pprev
        P[2:m-1, :]     ./= 2
    end
    ψ = σ * sqrt((n - 1) / (1 - ρ^2))
    return (collect(range(-ψ, ψ; length = n)), P)
end

"""
Each sector's marginal-cost levels, and their row-stochastic transition matrix. The Rouwenhorst
matrix depends on `ρ_z` and `N_z` alone, so every sector shares it and differs only in its levels.
"""
function marginal_cost(p = ns_params)
    _, P_z = rouwenhorst(p.ρ_z, 1.0, p.N_z)
    levels = [exp.(first(rouwenhorst(p.ρ_z, σ, p.N_z))) for σ in p.σ_z]
    return (levels, P_z)
end

"Log-spaced relative-price grid with step `δ`."
price_grid(p = ns_params) = exp.(log(p.p_lo) .+ p.δ .* (0:p.N_p-1))

"""
Inflation erosion `K[to, from]`: a price slides down one grid step with probability `log(1+π)/δ`
and stays put otherwise, so it erodes by `log(1+π)` a month on average; the bottom is absorbing.
"""
function erosion_matrix(p = ns_params)
    q = log(1 + p.π) / p.δ
    return [(to == max(from - 1, 1)) * q + (to == from) * (1 - q) for to in 1:p.N_p, from in 1:p.N_p]
end

"Flow profit under CES demand, `D·(p^{1−ε} − z·p^{−ε})`."
ns_profit(price, z, p = ns_params) = p.D * (price^(1 - p.ε) - z * price^(-p.ε))

"Size of a price change from grid index `i` to `j`, in log points."
change_size(i, j, grid) = abs(log(grid[j]) - log(grid[i]))


# Firm block #
#------------#

"""
Build the Nakamura–Steinsson firm block on a layout whose `:sector` axis carries the sector types.
Nothing moves mass across sectors; each stage reads its sector's cost levels, free-reset
probability and menu cost from the `sector` index. The reset leaf reports, at its start and by
sector, the mass changing price, the mass changing at a free opportunity, the summed size of the
changes and the mass of changes below 5%; the block reports each sector's mass and mean price, and
the mass leaving it on each price step.
"""
function ns_firm(p = ns_params)
    zs, P_z = marginal_cost(p)
    grid    = price_grid(p)
    axes_base = (:price => Discrete(grid), :z => Discrete(1:p.N_z), :sector => Discrete(1:n_sectors(p)))
    layout  = GriddedLayout(axes_base..., :free => Discrete([:costly]))
    full    = GriddedLayout(axes_base..., :free => Discrete([:costly, :free]))

    shock   = MarkovStage(layout; axis = :z, transition_matrix = P_z')
    erosion = MarkovStage(layout; axis = :price, transition_matrix = erosion_matrix(p))
    profit  = UtilityStage(layout; utility = (; price, z, sector) -> ns_profit(price, zs[sector][z], p))
    draw    = MarkovStage(layout, full; axis = :free,
                          transition_matrix = (; sector) -> reshape([1 - p.α[sector], p.α[sector]], 2, 1))
    changed(cell) = cell.destinations != cell.price
    reset   = with_moments(
        ArgmaxStage(full; axis = :price,
                    reward = (; before, after, free, sector) -> after == before || free == :free ? 0.0 : -p.F[sector]);
        changes      = at_start((; cell) -> changed(cell) ? 1.0 : 0.0; by = :sector),
        free_changes = at_start((; free, cell) -> free == :free && changed(cell) ? 1.0 : 0.0; by = :sector),
        change_sizes = at_start((; cell) -> change_size(cell.price, cell.destinations, grid); by = :sector),
        small        = at_start((; cell) -> changed(cell) && change_size(cell.price, cell.destinations, grid) < 0.05 ? 1.0 : 0.0;
                                by = :sector))
    forget   = ForgetfulSumStage(full; axis = :free)
    discount = TimeDiscountingStage(layout; β = 1 / (1 + p.r))

    return with_moments(shock ∘ erosion ∘ profit ∘ draw ∘ reset ∘ forget ∘ discount;
        sector_mass  = at_start((; price) -> 1.0; by = :sector),
        sector_price = at_start(:price; by = :sector),
        price_mass   = at_end(1.0; by = :price))
end

"Initial distribution: uniform within each sector, scaled by the sector's expenditure weight."
function ns_initial(firm, p = ns_params)
    Λ   = ones(layout_size(start_layout(firm)))
    dim = axis_position(start_layout(firm), :sector)
    for s in 1:n_sectors(p)
        slice = selectdim(Λ, dim, s)
        slice .*= p.weight[s] / length(slice)
    end
    return Λ
end

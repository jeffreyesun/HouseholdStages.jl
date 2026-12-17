###########################################################################
# Caliendo, Dvorkin and Parro (2019) — moving across region–sector markets #
###########################################################################

# A worker who does not save is in one labor market, a region–sector pair, where
# non-employment counts as a sector. It earns the market's real wage, with log utility,
# then draws a Gumbel taste for every market and chooses where to be next period,
# paying a bilateral cost that adds a cost of changing region to a cost of changing
# sector. The within-period problem, in time order:
#
#     Earn ∘ Move ∘ Discount
#
#   Earn     — `UtilityStage`: log of the market's real wage, read from `env`; log b in
#              non-employment.
#   Move     — `MigrationStage` on `:market`: logit choice of next period's market at
#              Gumbel scale ν, paying τ_region + τ_sector to move.
#   Discount — `TimeDiscountingStage(β)`.
#
# Backward this is CDP's value function v[nj] = log w[nj] + ν·log Σ_ik exp((β·v[ik] − τ)/ν).
# The trade equilibrium that sets wages is the caller's; `steady_state.jl` stands in for
# it with a downward-sloping labor demand in each market, w = A·L^(−α).

using HouseholdStages


# Parameters #
#------------#

@kwdef struct CDPParams
    β :: Float64 = 0.96
    regions :: Vector{Symbol} = [:r1, :r2, :r3]
    sectors :: Vector{Symbol} = [:non, :mfg, :svc]    # :non is non-employment
    # Labor-demand productivity A[region, sector] (non-employment: the home value b).
    A :: Matrix{Float64} = [1.6  1.3  1.0;
                            1.6  1.0  1.0;
                            1.6  0.9  1.0]
    α :: Float64 = 0.4                    # inverse labor-demand elasticity
    τ_region :: Float64 = 3.0             # cost of changing region
    τ_sector :: Float64 = 1.0             # cost of changing sector
    ν        :: Float64 = 0.6             # Gumbel scale of the market tastes
    shock    :: Float64 = 0.85            # region 1's manufacturing productivity after the shock
end

Base.Broadcast.broadcastable(p::CDPParams) = Ref(p)

const cdp_params = CDPParams()


# Markets and moving costs (plain data) #
#---------------------------------------#

"The markets, region-major: `(:r1_non, :r1_mfg, :r1_svc, :r2_non, …)`."
markets(p = cdp_params) = [Symbol(r, :_, s) for r in p.regions for s in p.sectors]

"The `(region, sector)` indices of market `k`."
region_sector(k, p = cdp_params) = (n = length(p.sectors); (region = cld(k, n), sector = mod1(k, n)))

"The `[destination, origin]` moving cost: τ_region if the region changes, plus τ_sector if the sector does."
function moving_cost_matrix(p = cdp_params)
    cost(j, i) = (a = region_sector(j, p); o = region_sector(i, p);
                  (a.region != o.region) * p.τ_region + (a.sector != o.sector) * p.τ_sector)
    return [cost(j, i) for j in eachindex(markets(p)), i in eachindex(markets(p))]
end


# Household chain assembly #
#--------------------------#

"""
Build the CDP worker block `Earn ∘ Move ∘ Discount` over `:market`, with the population of each
market and non-employment and manufacturing employment attached at the start of the period.
"""
function cdp_household(p = cdp_params)
    levels = markets(p)
    layout = GriddedLayout(:market => Discrete(levels))
    index(market) = findfirst(==(market), levels)

    earn = UtilityStage(layout; utility = (; market, env) -> log(env.w[index(market)]))
    move = MigrationStage(layout; axis = :market,
        migration_cost = moving_cost_matrix(p),
        ε              = p.ν,
    )
    discount = TimeDiscountingStage(layout; β = p.β)

    sector_is(s) = (; market) -> p.sectors[region_sector(index(market), p).sector] == s ? 1.0 : 0.0
    return with_moments(earn ∘ move ∘ discount;
        nonemployment = at_start(sector_is(:non)),
        manufacturing = at_start(sector_is(:mfg)),
        market_mass   = at_start(1.0; by = :market),
    )
end


# Labor demand: the caller's stand-in for the trade equilibrium #
#---------------------------------------------------------------#

"""
Wages by market at employment `L` and productivity `A`: `A·L^(−α)` in each sector, the home value
`A` itself in non-employment.
"""
function market_wages(L, A, p = cdp_params)
    map(eachindex(L)) do k
        (; region, sector) = region_sector(k, p)
        p.sectors[sector] == :non ? A[region, sector] : A[region, sector] * L[k]^(-p.α)
    end
end

"Productivity after the shock to region 1's manufacturing."
shocked_productivity(p = cdp_params) = (A = copy(p.A); A[1, 2] *= p.shock; A)

"The env consumed by the chain: the wage in every market."
cdp_env(w) = (; w)

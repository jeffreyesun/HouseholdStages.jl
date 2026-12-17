###########################################################################
# Dix-Carneiro (2014) — sector choice with sector-specific experience      #
###########################################################################

# A risk-neutral worker who does not save chooses each year among non-employment and
# two sectors, tradables and non-tradables. Workers differ in a permanent comparative
# advantage θ in tradables, drawn at entry. Each year worked in a sector adds a year of
# that sector's experience, which raises the wage there by much more than elsewhere, and
# moving between sectors costs a switching cost; so a worker's history ties it to a
# sector, and a trade liberalisation reallocates labor slowly. Workers retire at a
# constant rate and are replaced by entrants with no experience. The within-period
# problem, in time order:
#
#     Switch ∘ Earn ∘ GainExperienceT ∘ GainExperienceN ∘ Discount ∘ Retire ∘ Enter
#
#   Switch          — `SectorSwitchingStage` on `:sector`: logit choice of this year's
#                     sector; moving between the two sectors costs C, entering a sector
#                     from non-employment costs C_entry, leaving for non-employment is free.
#   Earn            — `UtilityStage`: the sector's wage,
#                     w_s·exp(±θ/2 + γ_own·exp_s − γ_own2·exp_s² + γ_cross·exp_other),
#                     or the home value b; sector wages are read from `env`.
#   GainExperience  — two `MarkovStage`s, on `:exp_T` and `:exp_N`: the experience of the
#                     sector worked in rises by a year, up to a cap at the profile's peak;
#                     the other stays.
#   Discount        — `TimeDiscountingStage(β)`.
#   Retire          — `ExogenousExit`: a share 1 − s of workers retires, valued at 0.
#   Enter           — `EntryStage`: entrants with no experience arrive in non-employment,
#                     with θ drawn from a discretised normal, replacing the retirees.
#
# The trade shock and the wages it moves are the caller's.

using HouseholdStages


# Parameters #
#------------#

"Weights of a normal with standard deviation `σ` on the points `θ`, normalised to sum to one."
normalised_normal_weights(θ, σ) = (w = exp.(-θ .^ 2 ./ 2σ^2); w ./ sum(w))

@kwdef struct DixCarneiroParams
    β :: Float64 = 0.95
    survival :: Float64 = 0.975                  # retirement at 2.5% a year: a 40-year career
    sectors  :: Vector{Symbol}  = [:home, :T, :N]
    w        :: Vector{Float64} = [0.0, 1.0, 1.0]       # base wage per sector (home unused)
    w_shock  :: Vector{Float64} = [0.0, 0.95, 1.0]      # tradables wage after liberalisation
    b        :: Float64 = 0.5                    # value of a year in non-employment
    γ_own    :: Float64 = 0.06                   # log-wage return to a year of own-sector experience
    γ_own2   :: Float64 = 0.0015                 # its concavity: the own-sector profile peaks at γ_own/2γ_own2 = 20 years
    γ_cross  :: Float64 = 0.01                   # log-wage return to a year of experience in the other sector
    C        :: Float64 = 2.5                    # switching cost between T and N, in annual wages
    C_entry  :: Float64 = 0.5                    # cost of entering a sector from non-employment
    ν        :: Float64 = 0.6                    # Gumbel scale of the sector tastes
    θ        :: Vector{Float64} = collect(range(-0.45, 0.45, length = 7))   # log comparative advantage in T
    θ_weight :: Vector{Float64} = normalised_normal_weights(θ, 0.25)        # its distribution among entrants
    N_exp    :: Int     = 21                     # experience levels 0:20 (20 = twenty years or more, the profile's peak)
end

Base.Broadcast.broadcastable(p::DixCarneiroParams) = Ref(p)

const dix_carneiro_params = DixCarneiroParams()


# Plain data: switching costs and experience transitions #
#--------------------------------------------------------#

"The `[destination, origin]` switching cost over `(:home, :T, :N)`."
function switching_cost_matrix(p = dix_carneiro_params)
    cost(j, i) = j == i || p.sectors[j] == :home ? 0.0 :
                 p.sectors[i] == :home           ? p.C_entry : p.C
    return [cost(j, i) for j in eachindex(p.sectors), i in eachindex(p.sectors)]
end

"""
The experience transitions `[to, from]` on `N` levels: `gain` adds a year (the top level
absorbs), `keep` is the identity.
"""
function experience_transitions(N)
    gain = zeros(N, N)
    for k in 1:N
        gain[min(k + 1, N), k] = 1.0
    end
    return (; gain, keep = float.(1:N .== (1:N)'))
end

"""
The wage of a worker of comparative advantage `θ` in `sector` with experience `(exp_T, exp_N)`
at base wages `w`: `θ/2` raises the log wage in tradables and lowers it in non-tradables.
"""
function wage(sector, θ, exp_T, exp_N, w, p = dix_carneiro_params)
    sector == :home && return p.b
    own, other, tilt = sector == :T ? (exp_T, exp_N, θ / 2) : (exp_N, exp_T, -θ / 2)
    return w[findfirst(==(sector), p.sectors)] *
           exp(tilt + p.γ_own * own - p.γ_own2 * own^2 + p.γ_cross * other)
end


# Household chain assembly #
#--------------------------#

"""
Build the Dix-Carneiro worker block over `(θ, exp_T, exp_N, sector, exiting)`, with the year's sector
shares, own-sector experience and sector-by-experience mass attached after the sector choice.
"""
function dix_carneiro_household(p = dix_carneiro_params)
    exp_levels = collect(0:p.N_exp - 1)
    layout = GriddedLayout(
        :θ       => Discrete(p.θ),
        :exp_T   => Discrete(exp_levels),
        :exp_N   => Discrete(exp_levels),
        :sector  => Discrete(p.sectors),
        :exiting => Discrete([0]),                  # size 1; the exit stage grows it to 2
    )
    X = experience_transitions(p.N_exp)

    in_sector(s) = (; sector) -> sector == s ? 1.0 : 0.0
    switch = with_moments(                           # the year's employment, after the choice
        SectorSwitchingStage(layout;
            switching_cost = switching_cost_matrix(p),
            ε              = p.ν,
        );
        L_home   = at_end(in_sector(:home)), L_T = at_end(in_sector(:T)), L_N = at_end(in_sector(:N)),
        exp_in_T = at_end((; sector, exp_T) -> sector == :T ? Float64(exp_T) : 0.0),
        exp_in_N = at_end((; sector, exp_N) -> sector == :N ? Float64(exp_N) : 0.0),
        sector_exp_mass = at_end(1.0; by = (:sector, :exp_T)),
    )
    earn = UtilityStage(layout;
        utility = (; sector, θ, exp_T, exp_N, env) -> wage(sector, θ, exp_T, exp_N, env.w, p),
    )
    gain_T = MarkovStage(layout; axis = :exp_T,
        transition_matrix = (; sector) -> sector == :T ? X.gain : X.keep)
    gain_N = MarkovStage(layout; axis = :exp_N,
        transition_matrix = (; sector) -> sector == :N ? X.gain : X.keep)
    discount = TimeDiscountingStage(layout; β = p.β)
    retire   = ExogenousExit(layout; survival = p.survival, bequest = 0.0)
    enter    = EntryStage(layout;
        entry = (; θ, exp_T, exp_N, sector) -> exp_T == 0 && exp_N == 0 && sector == :home ?
            (1 - p.survival) * p.θ_weight[findfirst(==(θ), p.θ)] : 0.0,
    )

    return switch ∘ earn ∘ gain_T ∘ gain_N ∘ discount ∘ retire ∘ enter
end


# Env builder (plain function) #
#------------------------------#

"The env consumed by the chain: the base wage per sector."
dix_carneiro_env(w) = (; w)

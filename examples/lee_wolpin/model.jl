###########################################################################
# Lee and Wolpin (2006) — sector choice over the life cycle                #
###########################################################################

# A risk-neutral worker who does not save lives a fixed number of periods. Each period
# it chooses among home and two sectors, goods and services, under Gumbel tastes; a
# period worked in a sector adds to that sector's experience, which raises the wage
# there, and moving between sectors costs a mobility cost. Young workers, with little
# experience and a long horizon, move often; older ones rarely do. The within-period
# problem, in time order:
#
#     Switch ∘ Earn ∘ GainExperienceG ∘ GainExperienceS ∘ Discount ∘ Age ∘ Enter
#
#   Switch          — `SectorSwitchingStage` on `:sector`: logit choice of this period's
#                     sector; C between the sectors, C_entry from home, free to go home.
#   Earn            — `UtilityStage`: w_s·exp(γ_own·own + γ_cross·other), or the home value b.
#   GainExperience  — `MarkovStage`s on `:exp_G` and `:exp_S`: a period of experience in
#                     the sector worked in (capped).
#   Discount        — `TimeDiscountingStage(β)`.
#   Age             — `AdvanceAgeStage`: every worker ages one period; the oldest retire,
#                     leaving with no continuation value.
#   Enter           — `EntryStage`: a new cohort arrives at age 1, at home with no experience.
#
# Sector wages are fixed (partial equilibrium); their determination is the caller's.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct LeeWolpinParams
    β :: Float64 = 0.92                           # per period of two years
    N_age :: Int = 20                             # working life of 20 two-year periods
    N_exp :: Int = 9                              # experience levels 0:8 periods (8 absorbs)
    sectors :: Vector{Symbol}  = [:home, :G, :S]
    w       :: Vector{Float64} = [0.0, 1.0, 1.0]  # base wage per sector (home unused)
    b       :: Float64 = 0.9                      # value of a period at home
    γ_own   :: Float64 = 0.08                     # log-wage return to a period of own-sector experience
    γ_cross :: Float64 = 0.02                     # ... to a period of experience in the other sector
    C       :: Float64 = 0.8                      # mobility cost between goods and services
    C_entry :: Float64 = 0.3                      # cost of entering a sector from home
    ν       :: Float64 = 0.5                      # Gumbel scale of the sector tastes
end

Base.Broadcast.broadcastable(p::LeeWolpinParams) = Ref(p)

const lee_wolpin_params = LeeWolpinParams()


# Plain data: mobility costs, experience transitions, wages #
#-----------------------------------------------------------#

"The `[destination, origin]` mobility cost over `(:home, :G, :S)`."
function mobility_cost_matrix(p = lee_wolpin_params)
    cost(j, i) = j == i || p.sectors[j] == :home ? 0.0 :
                 p.sectors[i] == :home           ? p.C_entry : p.C
    return [cost(j, i) for j in eachindex(p.sectors), i in eachindex(p.sectors)]
end

"""
The experience transitions `[to, from]` on `N` levels: `gain` adds a period (the top level
absorbs), `keep` is the identity.
"""
function experience_transitions(N)
    gain = zeros(N, N)
    for k in 1:N
        gain[min(k + 1, N), k] = 1.0
    end
    return (; gain, keep = float.(1:N .== (1:N)'))
end

"The wage of a worker in `sector` with experience `(exp_G, exp_S)` at base wages `w`."
function wage(sector, exp_G, exp_S, w, p = lee_wolpin_params)
    sector == :home && return p.b
    own, other = sector == :G ? (exp_G, exp_S) : (exp_S, exp_G)
    return w[findfirst(==(sector), p.sectors)] * exp(p.γ_own * own + p.γ_cross * other)
end


# Household chain assembly #
#--------------------------#

"""
Build the Lee–Wolpin worker block over `(exp_G, exp_S, sector, age)`, with the period's sector
shares attached after the sector choice and the by-age population, employment and earnings
moments at its start and end.
"""
function lee_wolpin_household(p = lee_wolpin_params)
    exp_levels = collect(0:p.N_exp - 1)
    layout = GriddedLayout(
        :exp_G  => Discrete(exp_levels),
        :exp_S  => Discrete(exp_levels),
        :sector => Discrete(p.sectors),
        :age    => Discrete(collect(1:p.N_age)),
    )
    X = experience_transitions(p.N_exp)

    in_sector(s) = (; sector) -> sector == s ? 1.0 : 0.0
    earnings     = (; sector, exp_G, exp_S, env) ->
        sector == :home ? 0.0 : wage(sector, exp_G, exp_S, env.w, p)
    switch = with_moments(
        SectorSwitchingStage(layout;
            switching_cost = mobility_cost_matrix(p),
            ε              = p.ν,
        );
        L_home = at_end(in_sector(:home)), L_G = at_end(in_sector(:G)), L_S = at_end(in_sector(:S)),
        age_mass     = at_start(1.0; by = :age),
        age_G        = at_end(in_sector(:G); by = :age),
        age_S        = at_end(in_sector(:S); by = :age),
        age_earnings = at_end(earnings; by = :age),
    )
    earn = UtilityStage(layout;
        utility = (; sector, exp_G, exp_S, env) -> wage(sector, exp_G, exp_S, env.w, p),
    )
    gain_G = MarkovStage(layout; axis = :exp_G,
        transition_matrix = (; sector) -> sector == :G ? X.gain : X.keep)
    gain_S = MarkovStage(layout; axis = :exp_S,
        transition_matrix = (; sector) -> sector == :S ? X.gain : X.keep)
    discount = TimeDiscountingStage(layout; β = p.β)
    age      = AdvanceAgeStage(layout; absorb_top = false)
    enter    = EntryStage(layout;
        entry = (; exp_G, exp_S, sector, age) ->
            age == 1 && exp_G == 0 && exp_S == 0 && sector == :home ? 1 / p.N_age : 0.0,
    )

    return switch ∘ earn ∘ gain_G ∘ gain_S ∘ discount ∘ age ∘ enter
end


# Env builder (plain function) #
#------------------------------#

"The env consumed by the chain: the base wage per sector."
lee_wolpin_env(w) = (; w)

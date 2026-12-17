###########################################################################
# Dvorkin (2014) — sectoral reallocation through unemployment              #
###########################################################################

# A risk-neutral worker who does not save is attached to one of three sectors and is
# either employed there or unemployed. Each period it draws Gumbel tastes and chooses
# its next status: work in its own sector, or be unemployed, either in its own sector
# or — paying a switching cost — attached to another. Keeping a job is free; an
# unemployed worker pays a re-employment cost κ to start work, so a separated worker
# stays unemployed for some periods. A worker can only start work in the sector it is
# attached to, so every move between sectors passes through unemployment, and a
# sectoral shock shows up as unemployment while workers reallocate. The within-period
# problem, in time order:
#
#     Separate ∘ Choose ∘ Earn ∘ Discount
#
#   Separate — `MarkovStage` on `:status`: an employed worker loses its job at rate δ and
#              becomes unemployed in its own sector.
#   Choose   — `SectorSwitchingStage` on `:status`: logit choice of the next status,
#              costing C to attach to another sector and κ to go from unemployment to
#              work; working in another sector at once is ruled out by an infinite cost.
#   Earn     — `UtilityStage`: the sector's wage, read from `env`, or the unemployment value b.
#   Discount — `TimeDiscountingStage(β)`.
#
# Sector wages, and the sectoral shocks that move them, are the caller's.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct DvorkinParams
    β :: Float64 = 0.95
    sectors :: Vector{Symbol}  = [:s1, :s2, :s3]
    w       :: Vector{Float64} = [1.0, 1.0, 1.0]     # sector wages in the steady state
    b       :: Float64 = 0.4                          # value of a period of unemployment
    δ       :: Float64 = 0.03                         # job separation rate
    C       :: Float64 = 2.0                          # cost of attaching to another sector
    κ       :: Float64 = 2.0                          # cost of starting work from unemployment
    ν       :: Float64 = 0.5                          # Gumbel scale of the status tastes
    shock   :: Float64 = -0.15                        # permanent change in sector 1's wage
end

Base.Broadcast.broadcastable(p::DvorkinParams) = Ref(p)

const dvorkin_params = DvorkinParams()


# The status axis and its plain-data transitions #
#------------------------------------------------#

"The status levels: unemployed attached to each sector, then employed in each sector."
statuses(p = dvorkin_params) = vcat([Symbol(:u_, s) for s in p.sectors], [Symbol(:e_, s) for s in p.sectors])

"The sector index and employment of status level `k` (levels `1:n` unemployed, `n+1:2n` employed)."
status_of(k, p = dvorkin_params) =
    (n = length(p.sectors); (sector = mod1(k, n), employed = k > n))

"The separation transition `[to, from]`: an employed worker becomes unemployed in its sector at rate δ."
function separation_matrix(p = dvorkin_params)
    n = length(p.sectors)
    K = zeros(2n, 2n)
    for k in 1:2n
        (; sector, employed) = status_of(k, p)
        employed ? (K[sector, k] = p.δ; K[k, k] = 1 - p.δ) : (K[k, k] = 1.0)
    end
    return K
end

"""
The status-choice cost `[destination, origin]`: C to attach to another sector, infinite to work
anywhere but the sector of origin, κ to start work from unemployment, zero otherwise.
"""
function status_cost_matrix(p = dvorkin_params)
    n = length(p.sectors)
    function cost(j, i)
        d, o = status_of(j, p), status_of(i, p)
        d.sector != o.sector && return d.employed ? Inf : p.C
        return d.employed && !o.employed ? p.κ : 0.0
    end
    return [cost(j, i) for j in 1:2n, i in 1:2n]
end


# Household chain assembly #
#--------------------------#

"""
Build the Dvorkin worker block `Separate ∘ Choose ∘ Earn ∘ Discount` over `:status`, with the
unemployment rate and each sector's employment attached after the status choice.
"""
function dvorkin_household(p = dvorkin_params)
    levels = statuses(p)
    layout = GriddedLayout(:status => Discrete(levels))
    index(status) = findfirst(==(status), levels)

    separate = MarkovStage(layout; axis = :status, transition_matrix = separation_matrix(p))
    choose   = moments_at_end(
        SectorSwitchingStage(layout; axis = :status,
            switching_cost = status_cost_matrix(p),
            ε              = p.ν,
        );
        unemployment = (; status) -> status_of(index(status), p).employed ? 0.0 : 1.0,
        E_s1         = (; status) -> status == :e_s1 ? 1.0 : 0.0,
        E_s2         = (; status) -> status == :e_s2 ? 1.0 : 0.0,
        E_s3         = (; status) -> status == :e_s3 ? 1.0 : 0.0,
        U_s1         = (; status) -> status == :u_s1 ? 1.0 : 0.0,
    )
    earn = UtilityStage(layout;
        utility = function (; status, env)
            (; sector, employed) = status_of(index(status), p)
            return employed ? env.w[sector] : p.b
        end,
    )
    discount = TimeDiscountingStage(layout; β = p.β)

    return separate ∘ choose ∘ earn ∘ discount
end


# Env builder (plain function) #
#------------------------------#

"The env consumed by the chain: the sector wage vector."
dvorkin_env(w) = (; w)

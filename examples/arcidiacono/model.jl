###########################################################################
# Arcidiacono (2004), "Ability Sorting and the Returns to College Major"  #
###########################################################################

# A high-school graduate of observed math ability A (SAT math, in hundreds) chooses, in each of two
# college periods, a college j (low or high peer ability A_j) and a major k (natural science,
# business, social science/humanities, education), or enters the workforce, which is absorbing. The
# choice is a nested logit: schooling options in one nest, work in the other. College pays a flow
# utility in A, A_j and the effort A − A_j demands; the workforce pays log earnings, which rise with A,
# A_j and grades, and a preference for the major's jobs that varies with A.
#
# Learning. Unobserved ability in major k is A_uk = η₁ + η₂ₖ: η₁ transfers across majors, η₂ₖ does
# not. First-period grades carry the signal s = G₁ − Ĝ₁ = A_uk₁ + ε_g1. The student forecasts its
# second-period grades from s, through η₁ + η₂ if it stays in its major and through η₁ alone if it
# switches (the paper's (4)), and second-period utility rises with s.
#
# Values under beliefs, mass under the truth. The block carries the truth: η₁ and η₂ are axes, and
# grades are drawn from them. A choice must not read them, so wherever the value reaching a choice
# would depend on them, a `MarkovStage` on each hidden axis redraws it from what the student believes
# given what it knows. Backward, that stage takes the expectation of V under the belief. Forward, it
# redraws the hidden state from the belief: before any grade, the belief is the prior and the redraw
# is nature drawing ability; after the grade, the belief is the Bayesian posterior given s, and the
# population at each s already has that posterior as its distribution of (η₁, η₂), so the redraw moves
# no mass. The driver checks the second to machine precision.
#
# One chain is one cohort's college career, in time order:
#
#     Leave ∘ Enter ∘ Nest₁ ∘ Option₁ ∘ College₁ ∘ Prior(η₁) ∘ Prior(η₂) ∘ Grade₁ ∘ Discount
#           ∘ Nest₂ ∘ Option₂ ∘ Posterior(η₁) ∘ Posterior(η₂) ∘ College₂ ∘ Discount ∘ Workforce
#
#   Leave         — `MarkovStage` with a zero matrix: last pass's cohort enters the workforce and leaves.
#   Enter         — `EntryStage`: a cohort of unit mass over A, its hidden ability not yet drawn.
#   Nest, Option  — two `LogitChoiceStage`s, the nested logit: school or work at the outer scale, then
#                   a college and major within the school nest at the smaller inner scale. In period 2
#                   the option carries the costs of switching major and transferring college.
#   College       — `UtilityStage`: the period's flow utility, or the workforce's value for whoever
#                   leaves for work this period.
#   Prior         — `MarkovStage`s on `:η1` and `:η2`: nature draws learned ability from its prior.
#   Grade₁        — `MarkovStage` on `:signal`: the first-period grade signal, drawn given true ability.
#   Posterior     — `MarkovStage`s on `:η1` and `:η2`: the posterior p(η₁ | s), then p(η₂ | η₁, s).
#   Workforce     — `UtilityStage`: the graduate's workforce utility, at the second-period grades its
#                   true ability gives in expectation.
#
# Each period's choice sits on its own axis (`:choice1`, `:choice2`), so the block ends with the
# cohort's whole history: what it chose, the grades it saw, and its true ability.
#
# A redraw sits after the choice it serves and before the first stage that reads the hidden state:
# backward, the value then reaches the choice already averaged. Prior draws follow the first choice
# for that reason, though no student has yet learned anything.

using HouseholdStages


# Parameters #
#------------#

# Coefficients are the paper's one-type estimates (Tables 5–10), in utils per hundred SAT points or
# per grade point. The major constants are not reported; they are set here so that attendance and
# the dropout rate of each major come out near the paper's Table 12.
@kwdef struct ArcidiaconoParams
    majors   :: Vector{Symbol}  = [:ns, :bus, :soc, :edu]
    colleges :: Vector{Symbol}  = [:lo, :hi]
    A_j      :: Vector{Float64} = [4.9, 5.6]          # peer math ability of each college
    A        :: Vector{Float64} = [4.0, 5.0, 6.0]     # own SAT math, hundreds
    A_weight :: Vector{Float64} = [0.3, 0.4, 0.3]
    A_mean   :: Float64 = 5.0                         # sample means the premiums are measured at
    A_j_mean :: Float64 = 5.25

    # College utility (7)–(8), Tables 9–10
    κ1       :: Vector{Float64} = [-1.8, -1.7, -1.3, -1.6]   # major constants, period 1 (not reported)
    κ2       :: Vector{Float64} = [0.5, 0.6, 0.7, 0.5]       # major constants, period 2 (not reported)
    α_math   :: Vector{Float64} = [0.0511, 0.0296, 0.0003, 0.0066]
    α_rel    :: Vector{Float64} = [0.2434, 0.1118, 0.1232, 0.1155]  # effort: relative math ability A − A_j
    α_rel2   :: Float64 = -0.0103                     # relative ability squared
    φ1       :: Float64 = 5.1049                      # workplace taste for ability, relative to college
    φ2       :: Float64 = 4.0071                      # taste for college quality, relative to ability
    ψ        :: Vector{Float64} = [3.3314, 1.9456, 3.0493, 2.2684]  # period-2 utility per grade point of s
    switch   :: Vector{Float64} = [2.0541, 2.6595, 0.8508, 2.5851]  # cost of switching into each major
    transfer :: Float64 = 2.1362                      # cost of transferring college

    # Workforce (1), (6), Tables 7–8
    α_w        :: Float64 = 2.2378                    # utility per unit of log earnings
    premium    :: Vector{Float64} = [0.197, 0.159, 0.094, -0.012]   # over no college, average male
    γw_math    :: Vector{Float64} = [0.0425, 0.0198, 0.0165, 0.0]
    γw_math_nc :: Float64 = 0.0304                    # return to math ability without college
    γw_quality :: Vector{Float64} = [0.0617, 0.0032, 0.0557, 0.0]
    γw_grades  :: Vector{Float64} = [0.0617, 0.2742, 0.1076, 0.1264]

    # Grades (2)–(3), Tables 4–6
    G_mean       :: Vector{Float64} = [2.85, 2.62, 2.84, 2.70]  # first-period mean GPA by major
    γg_math      :: Vector{Float64} = [0.1502, 0.1060, 0.0944, 0.0592]
    γg_quality   :: Float64 = -1.0544                 # college quality, relative to the ability coefficient
    γg2_const    :: Float64 = 0.4532
    γg2_expected :: Float64 = 0.8274                  # γ_g6, on expected GPA and on A_uk
    γg2_switch   :: Float64 = -0.0297
    σ_s          :: Float64 = 0.55                    # sd of the first-period grade surprise s
    snr_stay     :: Float64 = 0.54                    # var(η₁ + η₂)/var(s), paper §4.1
    snr_switch   :: Float64 = 0.45                    # var(η₁)/var(s)

    # Choice scales (Table 10): period 2's outer scale is the normalisation
    μ_outer  :: Vector{Float64} = [sqrt(0.3651), 1.0]
    nesting  :: Vector{Float64} = [0.6160, 0.6466]
    β        :: Float64 = 1.0081^2                    # the paper's yearly factor, over a two-year period

    N_η1     :: Int = 5
    N_η2     :: Int = 5
    N_signal :: Int = 7                               # odd, so s = 0 is a node
end

Base.Broadcast.broadcastable(p::ArcidiaconoParams) = Ref(p)

const arcidiacono_params = ArcidiaconoParams()


# Options #
#---------#

"The options, work first and then every college–major pair."
options(p = arcidiacono_params) = [:work; [Symbol(j, :_, k) for j in p.colleges for k in p.majors]]

"The college and major indices of a schooling option."
function school(o, p = arcidiacono_params)
    i = findfirst(==(o), options(p)) - 2
    return (; j = i ÷ length(p.majors) + 1, k = i % length(p.majors) + 1)
end


# Learning #
#----------#

"`n` nodes on ±`w`·σ with their normal weights."
function normal_nodes(σ, n, w)
    x = collect(range(-w * σ, w * σ; length = n))
    weight = exp.(-x .^ 2 ./ (2σ^2))
    return x, weight ./ sum(weight)
end

"""
The discretised learning problem: the prior nodes of η₁ and η₂, the signal nodes, the likelihood
`L[m, i, j]` of signal node m given (η₁ᵢ, η₂ⱼ), and the posteriors p(η₁ | s) and p(η₂ | η₁, s) that
Bayes' rule gives on that grid, so belief and truth are the same discrete model.
"""
function learning(p = arcidiacono_params)
    var_s = p.σ_s^2
    η1, π1 = normal_nodes(sqrt(p.snr_switch * var_s), p.N_η1, 2.0)
    η2, π2 = normal_nodes(sqrt((p.snr_stay - p.snr_switch) * var_s), p.N_η2, 2.0)
    s, _   = normal_nodes(p.σ_s, p.N_signal, 2.5)
    σ_g    = sqrt((1 - p.snr_stay) * var_s)
    L = [exp(-(s[m] - η1[i] - η2[j])^2 / (2σ_g^2)) for m in eachindex(s), i in eachindex(η1), j in eachindex(η2)]
    L ./= sum(L; dims = 1)
    joint = reshape(π1, 1, :) .* reshape(π2, 1, 1, :) .* L          # [m, i, j]
    post1 = permutedims(dropdims(sum(joint; dims = 3); dims = 3) ./ sum(joint; dims = (2, 3))[:, :, 1])  # [i, m]
    post2 = permutedims(joint ./ sum(joint; dims = 3), (3, 2, 1))   # [j, i, m]
    return (; η1, π1, η2, π2, s, L, post1, post2)
end

"The `[to, from]` matrix moving every level to the distribution `col`."
redraw(col) = repeat(col, 1, length(col))


# Grades and utility #
#--------------------#

"Expected first-period GPA, Ĝ₁, in college `j` and major `k` at ability `A`."
Ĝ1(A, j, k, p = arcidiacono_params) =
    p.G_mean[k] + p.γg_math[k] * ((A - p.A_mean) + p.γg_quality * (p.A_j[j] - p.A_j_mean))

"""
The taste for major `k` in college `j` that varies with ability, α₁ₖ·A + α₂ₖ·A_j with α₂ₖ = φ₂·α₁ₖ
(the paper's (15)), measured from the sample means; its level is the major's constant.
"""
taste(A, j, k, p = arcidiacono_params) = p.α_math[k] * ((A - p.A_mean) + p.φ2 * (p.A_j[j] - p.A_j_mean))

"The flow utility of period `t` in college `j`, major `k`: taste for the major, quality and effort."
function college_utility(t, A, j, k, p = arcidiacono_params)
    gap = A - p.A_j[j]
    return (t == 1 ? p.κ1 : p.κ2)[k] + taste(A, j, k, p) + p.α_rel[k] * gap + p.α_rel2 * gap^2
end

"The workforce utility of entering with no degree, relative to the average entrant."
no_college_utility(A, p = arcidiacono_params) = p.α_w * p.γw_math_nc * (A - p.A_mean)

"""
The workforce utility of a graduate of college `j`, major `k`, with cumulative GPA `G`: log earnings
at the major's premium over no college, and the taste for the major's jobs, φ₁ times the college taste.
"""
workforce_utility(A, j, k, G, p = arcidiacono_params) =
    p.α_w * (log1p(p.premium[k]) + p.γw_math[k] * (A - p.A_mean) +
             p.γw_quality[k] * (p.A_j[j] - p.A_j_mean) + p.γw_grades[k] * (G - p.G_mean[k])) +
    p.φ1 * taste(A, j, k, p)

"""
Expected cumulative GPA of a student who saw signal `s` in option `o1` and graduates from `o2`, given
its true learned ability: second-period grades load on η₁ + η₂ in the same major and on η₁ alone in a
new one, whose η₂ is a fresh draw of mean zero.
"""
function cumulative_gpa(A, o1, o2, s, η1, η2, p = arcidiacono_params)
    c1, c2   = school(o1, p), school(o2, p)
    switched = c1.k != c2.k
    G1 = Ĝ1(A, c1.j, c1.k, p) + s
    G2 = p.γg2_const + p.γg2_expected * (Ĝ1(A, c2.j, c2.k, p) + η1 + (switched ? 0.0 : η2)) +
         p.γg2_switch * switched
    return (G1 + G2) / 2
end


# Choice costs #
#--------------#

"The `[dest, origin]` cost of each option on `track`: zero for the track's own options, `Inf` for the other's."
within_track_cost(track, p = arcidiacono_params) =
    [(o == :work) == (track == :work) ? 0.0 : Inf for o in options(p), _ in options(p)]

"""
The period-2 `[dest, origin]` cost from first-period option `o1` on `track`: switching major and
transferring college are paid on the move; a worker cannot return to school.
"""
function option2_cost(o1, track, p = arcidiacono_params)
    C = within_track_cost(track, p)
    (o1 == :work || track == :work) && return C
    c1 = school(o1, p)
    for (d, o2) in enumerate(options(p))
        o2 == :work && continue
        c2 = school(o2, p)
        C[d, :] .= (c1.k != c2.k) * p.switch[c2.k] + (c1.j != c2.j) * p.transfer
    end
    return C
end

"The `[dest, origin]` cost of the outer nest in period 2: a period-1 worker stays a worker."
nest2_cost(o1) = o1 == :work ? [Inf Inf; 0.0 0.0] : zeros(2, 2)


# Household chain assembly #
#--------------------------#

"""
Build the Arcidiacono student block over `(A, η1, η2, signal, track, choice1, choice2)`, one pass a
cohort's two college periods. Attaches the joint distribution entering and leaving the posterior
redraw, `pre_belief` and `post_belief`, whose agreement is the check that it moves no mass.
"""
function arcidiacono_household(p = arcidiacono_params)
    ℓ = learning(p)
    O = options(p)
    layout = GriddedLayout(
        :A       => Discrete(p.A),
        :η1      => Discrete(ℓ.η1),
        :η2      => Discrete(ℓ.η2),
        :signal  => Discrete(ℓ.s),
        :track   => Discrete([:school, :work]),
        :choice1 => Discrete(O),
        :choice2 => Discrete(O),
    )
    mid(x) = x[(length(x) + 1) ÷ 2]
    at(x, v) = findfirst(==(v), x)

    leave = MarkovStage(layout; axis = :A, transition_matrix = zeros(length(p.A), length(p.A)))
    enter = EntryStage(layout;
        entry = (; A, η1, η2, signal, track, choice1, choice2) ->
            η1 == mid(ℓ.η1) && η2 == mid(ℓ.η2) && signal == mid(ℓ.s) && track == :school &&
            choice1 == :work && choice2 == :work ? p.A_weight[at(p.A, A)] : 0.0,
    )

    nest(t; cost) = LogitChoiceStage(layout; axis = :track, cost_matrix = cost, ε = p.μ_outer[t])
    option(t, axis; cost) = LogitChoiceStage(layout; axis, cost_matrix = cost, ε = p.nesting[t] * p.μ_outer[t])

    nest1   = nest(1; cost = zeros(2, 2))
    option1 = option(1, :choice1; cost = (; track) -> within_track_cost(track, p))
    college1 = UtilityStage(layout;
        utility = (; A, choice1) -> choice1 == :work ? no_college_utility(A, p) :
                                    college_utility(1, A, school(choice1, p)..., p))
    prior1 = MarkovStage(layout; axis = :η1, transition_matrix = redraw(ℓ.π1))
    prior2 = MarkovStage(layout; axis = :η2, transition_matrix = redraw(ℓ.π2))
    grade1 = MarkovStage(layout; axis = :signal,
        transition_matrix = (; η1, η2, choice1) -> choice1 == :work ? float.(ℓ.s .== ℓ.s') :
                                                   redraw(ℓ.L[:, at(ℓ.η1, η1), at(ℓ.η2, η2)]))
    discount1 = TimeDiscountingStage(layout; β = p.β)

    nest2   = nest(2; cost = (; choice1) -> nest2_cost(choice1))
    option2 = option(2, :choice2; cost = (; choice1, track) -> option2_cost(choice1, track, p))
    believe1 = MarkovStage(layout; axis = :η1,
        transition_matrix = (; signal, choice1) -> redraw(choice1 == :work ? ℓ.π1 : ℓ.post1[:, at(ℓ.s, signal)]))
    believe2 = MarkovStage(layout; axis = :η2,
        transition_matrix = (; η1, signal, choice1) ->
            redraw(choice1 == :work ? ℓ.π2 : ℓ.post2[:, at(ℓ.η1, η1), at(ℓ.s, signal)]))
    belief = with_moments(believe1 ∘ believe2;
        pre_belief  = at_start(1.0; by = axisnames(layout)),
        post_belief = at_end(1.0; by = axisnames(layout)))
    college2 = UtilityStage(layout;
        utility = (; A, choice1, choice2, signal) ->
            choice1 == :work ? 0.0 :
            choice2 == :work ? no_college_utility(A, p) :
            college_utility(2, A, school(choice2, p)..., p) + p.ψ[school(choice2, p).k] * signal)
    discount2 = TimeDiscountingStage(layout; β = p.β)
    workforce = UtilityStage(layout;
        utility = (; A, η1, η2, signal, choice1, choice2) ->
            choice1 == :work || choice2 == :work ? 0.0 :
            workforce_utility(A, school(choice2, p).j, school(choice2, p).k,
                              cumulative_gpa(A, choice1, choice2, signal, η1, η2, p), p))

    return leave ∘ enter ∘ nest1 ∘ option1 ∘ college1 ∘ prior1 ∘ prior2 ∘ grade1 ∘ discount1 ∘
           nest2 ∘ option2 ∘ belief ∘ college2 ∘ discount2 ∘ workforce
end

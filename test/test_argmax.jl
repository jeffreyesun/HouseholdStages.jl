using Test
using Random
using HouseholdStages

# Direct tests of the brute `ArgmaxStage`: the reward `M`-source API and the closure-lowering ⇔
# matrix equivalence (the construction the grid-snapped CS recipe in examples/additional_stages/
# relies on).
#
# The reward is an ordinary matrix source `M[after, before]` on the choice axis — a
# `Matrix`, a `FromEnv`, or a closure `(; dep…, env) -> Matrix` — exactly like Markov's
# transition and Logit's cost. The declared deps size the U table.

@testset "ArgmaxStage — closure lowering equals the hand-built budget matrix" begin
    n_w = 64
    g = [exp(t) - 1.0 for t in range(0.0, log(101.0); length = n_w)]
    layout = GriddedLayout(
        :wealth => GriddedContinuous(g),
        :income => Discrete([0.6, 1.0, 1.4]),
    )

    # A pairwise payoff seated on the two layouts sweeps the SAME grid values the
    # hand-built matrix below indexes, so the two stages agree bit-for-bit — the
    # closure-lowering ⇔ matrix equivalence this testset exists for. (This lowering into a
    # discrete `ArgmaxStage` is what the removed CS `discrete = true` mode did; the recipe
    # survives in examples/additional_stages/continuous_argmax_gridsnapped.jl.)
    pay = (; before, after) -> before - after > 0 ? log(before - after) : -Inf
    cs  = ArgmaxStage(layout; reward = pay, axis = :wealth) ∘
          TimeDiscountingStage(layout; β = 0.96)

    # The reward as the ordinary (after, before) matrix on wealth: consumption
    # c = wealth_before − wealth_after, log utility, non-positive masked to -Inf —
    # exactly the matrix the lowering builds, so the two agree bit-for-bit.
    reward = [ g[before] - g[after] > 0 ? log(g[before] - g[after]) : -Inf
               for after in 1:n_w, before in 1:n_w ]
    ca = ArgmaxStage(layout; reward = reward, axis = :wealth) ∘
         TimeDiscountingStage(layout; β = 0.96)

    V_end = [0.1 * w_i + 0.05 * y_j for w_i in 1:n_w, y_j in 1:3]
    env   = NamedTuple()

    V_cs = copy(backward!(cs, V_end, env))
    V_ca = copy(backward!(ca, V_end, env))

    # The chosen next-wealth LEVEL: the end grid read at each cell's persisted destination index.
    chosen(leaf) = axis_grid(end_layout(leaf), :wealth)[Array(persisted(leaf).destinations)]
    @test chosen(first(components(cs))) == chosen(first(components(ca)))
    @test V_cs == V_ca                      # bit-identical (same arithmetic)

    Λ_start = rand(n_w, 3); Λ_start ./= sum(Λ_start)
    Λ_cs = copy(forward!(cs, Λ_start))
    Λ_ca = copy(forward!(ca, Λ_start))
    @test Λ_cs == Λ_ca
end

@testset "ArgmaxStage — reward deps size the U table" begin
    g = [0.0, 1.0, 2.0, 3.0]
    layout = GriddedLayout(
        :wealth => GriddedContinuous(g),
        :income => Discrete([1.0, 2.0]),
    )
    # A closure reward varying along income declares the income dep (a `+ 0.0 * income`
    # no-op): U must be full (size 2) along the income axis, dim 3 of the compact table.
    reward = (; income) -> [ g[b] - g[a] > 0 ? log(g[b] - g[a]) + 0.0 * income : -Inf
                                  for a in 1:4, b in 1:4 ]
    ca = ArgmaxStage(layout; reward = reward, axis = :wealth)
    @test size(ca.scratch.U.data, 3) == 2

    # A constant reward matrix has no deps ⇒ U is singleton along income.
    reward_c = [ g[b] - g[a] > 0 ? log(g[b] - g[a]) : -Inf for a in 1:4, b in 1:4 ]
    ca_c = ArgmaxStage(layout; reward = reward_c, axis = :wealth)
    @test size(ca_c.scratch.U.data, 3) == 1

    # An undeclared kwarg that is not a layout axis / env is rejected.
    reward_bad = (; income, typo, env) -> zeros(4, 4)
    @test_throws ErrorException ArgmaxStage(layout; reward = reward_bad, axis = :wealth)
end

@testset "ArgmaxStage — the fused small-axis sweep stays reachable" begin
    # The generic column path and the fused unit-stride scan must agree bit-for-bit, and `run_op!`
    # must still select the fused one for host arrays with a dep-free reward on a non-leading
    # operative dim — folding the column loop into the driver must not strand it.
    n_h = 5
    layout = GriddedLayout(
        :wealth => GriddedContinuous(collect(range(0.0, 4.0; length = 7))),
        :h      => Discrete(collect(1.0:n_h)),
        :z      => Discrete([0.5, 1.5]),
    )
    reward = [b - a >= 0 ? 0.5 * log1p(b - a) : -Inf for a in 1:n_h, b in 1:n_h]
    stage  = ArgmaxStage(layout; reward = reward, axis = :h)
    V_end  = float.(rand(MersenneTwister(20260730), 0:3, 7, n_h, 2))   # tie-heavy

    fused = copy(backward!(stage, V_end, nothing))
    pol_fused = copy(persisted(stage).destinations)

    rsrc = HouseholdStages.Source{:matrix}(reward)
    U    = HouseholdStages.matrix_field(Float64, layout, layout, :h, rsrc)
    op   = HouseholdStages.BruteSolveOp()

    # `run_op!` selects the fused method for host arrays: the method it resolves to is not the one a
    # `SubArray` boundary — excluded by the fused signature's `Array` refusals — resolves to.
    Ve  = view(V_end, :, :, :)
    Vs  = zeros(7, n_h, 2)
    pol = zeros(Int, 7, n_h, 2)
    lane(V) = which(HouseholdStages.run_op!, Tuple{typeof(op), typeof(Vs), typeof(pol), typeof(V), typeof(U)})
    @test lane(V_end) !== lane(Ve)

    # The fused lane, run through `run_op!` …
    Vf = zeros(7, n_h, 2); pf = zeros(Int, 7, n_h, 2)
    HouseholdStages.run_op!(op, Vf, pf, V_end, U; dims = Val(2))

    # … and the same problem forced onto the generic lane by a non-`Array` value buffer.
    Vg = zeros(7, n_h, 2); pg = zeros(Int, 7, n_h, 2)
    HouseholdStages.run_op!(op, Vg, pg, Ve, U; dims = Val(2))

    @test fused == Vf == Vg                 # bit-identical, not approximate
    @test pol_fused == pf == pg
end

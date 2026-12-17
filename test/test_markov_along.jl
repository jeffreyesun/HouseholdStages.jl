using Test
using HouseholdStages

@testset "MarkovStage — type stability" begin
    P = [0.9 0.1; 0.2 0.8]
    layout = GriddedLayout(
        :z => Discrete([0.5, 1.5]),
        :wealth => GriddedContinuous([0.0, 1.0, 2.0]),
    )
    stage = MarkovStage(layout; axis = :z, transition_matrix = P)
    V_end = ones(2, 3)
    @inferred backward!(stage, V_end, nothing)
end

# Dep-varying transition: an :addiction Markov whose into-addiction probability
# rises with unemployment. addiction levels [0,1] = clean/addicted; employment
# levels [1,2] = employed/unemployed. Per stratum the COLUMN-stochastic matrix is
# K[to,from] = [[1-pin pout]; [pin 1-pout]] with pin (clean→addicted) higher when
# unemployed. The stored fiber is K as given, varying along :employment only — a closure
# `(; employment) -> K` reading no env, so it is seated once at allocation.
@testset "MarkovStage — dep-varying transition (matrix closure)" begin
    layout = GriddedLayout(
        :addiction => Discrete([0, 1]),
        :employment => Discrete([1, 2]),
    )
    pin(emp)  = emp == 2 ? 0.30 : 0.05        # into-addiction prob — higher unemployed
    pout      = 0.20                          # recovery prob (employment-independent)
    Tmat(emp) = [1-pin(emp)  pout; pin(emp)  1-pout]

    stage = MarkovStage(layout; axis = :addiction,
                        transition_matrix = (; employment) -> Tmat(employment))

    # backward! seats the kernel; its compact storage is dep-only (2,2,employment) and each
    # fiber equals K per employment level.
    V_out = randn(2, 2)
    Λ_in  = rand(2, 2)
    V_in  = backward!(stage, V_out, nothing)
    K = parent(stage.kernel)                  # compact (n_out, n_in, dep…) storage
    @test size(K) == (2, 2, 2)                # (to, from, employment)
    @test K[:, :, 1] ≈ Tmat(1)
    @test K[:, :, 2] ≈ Tmat(2)
    @test K[:, :, 1] != K[:, :, 2]            # genuinely stratum-varying

    # V/Λ duality holds within each employment stratum (r = 0 for Markov), since the
    # kernel acts block-diagonally across :employment.
    Λ_out = forward!(stage, Λ_in)
    for e in 1:2                              # duality per employment column
        @test isapprox(sum(V_in[:, e] .* Λ_in[:, e]),
                       sum(V_out[:, e] .* Λ_out[:, e]); atol = 1e-12)
    end
end

# The base case, pinned by hand-computed numbers: a constant matrix with no deps.
@testset "MarkovStage — constant matrix, hand-computed backward" begin
    P = [0.7 0.3; 0.3 0.7]
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0]),
        :income => Discrete([0.5, 1.5]),
    )
    stage = MarkovStage(layout; axis = :income, transition_matrix = P)
    V_end = zeros(4, 2); V_end[:, 1] .= 1.0; V_end[:, 2] .= 4.0
    V_start = backward!(stage, V_end, nothing)
    # No dep axes ⇒ the compact storage is a plain (2,2) fiber equal to P (seated by backward!).
    @test reshape(parent(stage.kernel), 2, 2) == P
    @test all(isapprox.(V_start[:, 1], 0.7*1.0 + 0.3*4.0; atol = 1e-12))
    @test all(isapprox.(V_start[:, 2], 0.3*1.0 + 0.7*4.0; atol = 1e-12))
end

# Rectangular Markov: a 1×n ones row marginalizes the axis, which is what
# `ForgetfulSumStage` is built from.
@testset "MarkovStage — rectangular n×1 ones = marginalize (forget)" begin
    layout = GriddedLayout(:w => GriddedContinuous([0.0, 1.0]),
                           :t => Discrete([:a, :b, :c]))
    mk = MarkovStage(layout, resize_axis(layout, :t, 1);
                     axis = :t, transition_matrix = ones(1, 3))                # 3 `before` → 1 `after`
    @test HouseholdStages.layout_size(end_layout(mk)) == (2, 1)                # :t resized to 1

    V_end = reshape(Float64[10, 20], 2, 1)                                # (w, t = 1)
    V_start = copy(backward!(mk, V_end, nothing))                         # broadcast across t
    @test size(V_start) == (2, 3)
    @test all(V_start[:, t] == V_end[:, 1] for t in 1:3)

    Λ_start = Float64[0.1 0.2 0.3; 0.05 0.15 0.25]                        # (w = 2, t = 3)
    Λ_end = copy(forward!(mk, Λ_start))                                   # sum t out
    @test size(Λ_end) == (2, 1)
    @test vec(Λ_end) ≈ vec(sum(Λ_start; dims = 2)) atol = 1e-12
    # Bit-identical to the ForgetfulSum wrapper it backs, down to the ones-row it stores.
    fs = ForgetfulSumStage(layout; axis = :t)
    @test backward!(fs, V_end, nothing) == V_start
    @test size(parent(fs.kernel))[1:2] == (1, 3)
    @test all(parent(fs.kernel) .== 1)
end

# AdvanceAgeStage is sugar over MarkovStage: the shift-by-one transition `T[a+1, a] = 1` on an age
# axis, the oldest cohort held in place under `absorb_top` and rolled off the population otherwise.
@testset "AdvanceAgeStage — equals the hand-built shift-by-one MarkovStage, absorbing top or not" begin
    layout = GriddedLayout(
        :age => Discrete([1, 2, 3, 4]),
        :wealth => GriddedContinuous([0.0, 1.0, 2.0]),
    )
    shift(n; absorb_top) = [(j == i - 1) || (absorb_top && i == n && j == n) ? 1.0 : 0.0
                            for i in 1:n, j in 1:n]

    V_end   = reshape(Float64.(1:12), 4, 3)
    Λ_start = reshape(collect(range(0.02, 0.18; length = 12)), 4, 3)
    for absorb_top in (true, false)
        T     = shift(4; absorb_top = absorb_top)
        sugar = AdvanceAgeStage(layout; absorb_top = absorb_top)     # `:age` is the default axis
        hand  = MarkovStage(layout; axis = :age, transition_matrix = T)

        @test sugar isa MarkovStage
        @test sugar.spec.axis === :age
        @test sugar.spec.transition_matrix.payload == T              # absorbing top ⇒ T[n,n] = 1, else an empty column
        @test backward!(sugar, copy(V_end), nothing) == backward!(hand, copy(V_end), nothing)
        @test forward!(sugar, copy(Λ_start)) == forward!(hand, copy(Λ_start))
    end

    # The `axis` keyword takes an age axis under any name, sitting in any position of the layout.
    named  = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0]), :cohort => Discrete([1, 2, 3]))
    T3     = shift(3; absorb_top = true)
    cohort = AdvanceAgeStage(named; axis = :cohort)
    @test cohort.spec.axis === :cohort
    @test cohort.spec.transition_matrix.payload == T3
    V_cohort = [1.0 2.0 3.0; 4.0 5.0 6.0]                            # (wealth, cohort)
    @test backward!(cohort, copy(V_cohort), nothing) ==
          backward!(MarkovStage(named; axis = :cohort, transition_matrix = T3), copy(V_cohort), nothing)
end

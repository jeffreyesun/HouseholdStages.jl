using Test
using HouseholdStages
using HouseholdStages: masses

@testset "GriddedPopulation — wrap / unwrap / uniform" begin
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0]),
        :z => Discrete([0.5, 1.5]),
    )
    Λ = uniform_distribution(layout)
    @test Λ isa GriddedPopulation
    @test size(masses(Λ)) == (3, 2)
    @test isapprox(sum(Λ), 1.0; atol = 1e-12)
    @test all(isapprox.(masses(Λ), 1 / 6; atol = 1e-12))

    raw = rand(3, 2)
    @test as_population(raw) isa GriddedPopulation
    @test masses(as_population(raw)) === raw
    @test as_population(Λ) === Λ            # idempotent on a population
end

@testset "GriddedPopulation — forward! is the kernel acting on it, expectation its inner product" begin
    P = [0.8 0.2; 0.3 0.7]
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0]),
        :z => Discrete([0.5, 1.5]),
    )
    stage = MarkovStage(layout; axis = :z, transition_matrix = P)
    V_end   = randn(3, 2)
    V_start = copy(backward!(stage, V_end, nothing))         # seat the kernel

    Λ0 = uniform_distribution(layout)
    Λ1 = forward!(stage, Λ0)
    @test Λ1 isa GriddedPopulation                          # flows through unchanged in kind
    @test isapprox(sum(Λ1), 1.0; atol = 1e-12)              # mass conserved
    # Same numbers as the raw-array forward (the population is just a wrapper).
    @test masses(Λ1) ≈ forward!(stage, masses(Λ0))

    # ⟨V_in, Λ_in⟩ = ⟨V_out, Λ_out⟩, evaluated with the population inner product.
    @test isapprox(expectation(V_start, Λ0), expectation(V_end, Λ1); atol = 1e-12)
    @test expectation(ones(3, 2), Λ0) ≈ sum(Λ0)             # total mass
end

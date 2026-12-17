# Individual agents along a transition path: `simulate_paths`.

using Random: MersenneTwister

# A column-stochastic `K[to, from]` over four cells that mixes slowly enough for a fixed seed to land
# the empirical frequencies of 20,000 agents well inside `6/√n` of `Λ_T`.
const _Π_SLOW = [0.7 0.1 0.1 0.2
                 0.1 0.7 0.2 0.1
                 0.1 0.2 0.7 0.0
                 0.1 0.0 0.0 0.7]

@testset "simulate_paths — a Markov chain's empirical cell frequencies match Λ_T" begin
    layout = GriddedLayout(:z => Discrete([1, 2, 3, 4]))
    hh     = MarkovStage(layout; axis=:z, transition_matrix=_Π_SLOW)
    T, n   = 3, 20_000
    Λ_0    = [0.1, 0.2, 0.3, 0.4]

    res = simulate_paths(hh, fill(nothing, T), n, Λ_0, zeros(4); rng=MersenneTwister(2026))
    @test res.cells isa Matrix{Int} && size(res.cells) == (n, T+1)
    @test res.within isa Array{Int, 3} && size(res.within) == (n, T, 2)
    @test !any(==(0), res.cells)                       # a row total of 1 loses no agent

    (; Λ_path) = solve_transition_given_env_path!(hh, fill(nothing, T); Λ_0=Λ_0, V_T=zeros(4))
    frequencies = [count(==(c), res.cells[:, T+1]) for c in 1:4] ./ n
    @test all(abs.(frequencies .- vec(Λ_path[T+1])) .< 6/√n)
    @test all(t -> res.within[:, t, 1] == res.cells[:, t] && res.within[:, t, 2] == res.cells[:, t+1], 1:T)
end

@testset "simulate_paths — a PointwiseScale survival loses the right share of agents" begin
    layout = GriddedLayout(:z => Discrete([1, 2, 3, 4]))
    hh     = MarkovStage(layout; axis=:z, transition_matrix=_Π_SLOW) ∘
           PointwiseScaleStage(layout; forward=0.8)
    T, n   = 2, 20_000

    res = simulate_paths(hh, fill(nothing, T), n, [0.1, 0.2, 0.3, 0.4], zeros(4); rng=MersenneTwister(11))
    @test size(res.within) == (n, T, 3)                # the chain's two components, read between each

    survivors = count(!iszero, res.cells[:, T+1])
    @test abs(survivors/n - 0.8^T) < 6/√n
    @test 0 < survivors < n
    @test all(eachrow(res.cells)) do row
        j = findfirst(iszero, row)
        j === nothing || all(iszero, view(row, j:length(row))) # an exited agent stays exited
    end
end

@testset "simulate_paths — a deterministic chain landing on nodes reproduces forward! exactly" begin
    layout = GriddedLayout(:x => GriddedContinuous([0.0, 1.0, 2.0, 3.0]))
    hh     = DeterministicContinuousStage(layout; axis=:x, destination=(; x) -> x + 1) ∘
           IdentityStage(layout)
    share(cells) = [count(==(c), cells) for c in 1:4] ./ 1024

    res = simulate_paths(hh, fill(nothing, 1), 1024, fill(0.25, 4), zeros(4); rng=MersenneTwister(3))
    @test share(res.cells[:, 2]) == vec(forward!(hh, share(res.cells[:, 1])))
    @test res.within[:, 1, 1] == res.cells[:, 1]       # the period opens where the agents stand
    @test res.within[:, 1, 2] == res.within[:, 1, 3] == res.cells[:, 2]   # the identity moves no one
end

@testset "simulate_paths — a ProductStage component is refused by name" begin
    layout = GriddedLayout(:x => GriddedContinuous([0.0, 1.0, 2.0, 3.0]), :g => Discrete([1]))
    leaf() = DeterministicContinuousStage(layout; axis=:x, destination=(; x) -> x + 1)
    block  = product(leaf(), leaf(); axis=:g)

    err = try; simulate_paths(block, fill(nothing, 1), 2, fill(0.125, 4, 2), zeros(4, 2)); nothing; catch e; e; end
    @test err isa ErrorException && occursin("ProductStage", err.msg) && occursin("`g`", err.msg)
end

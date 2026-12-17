using Test
using HouseholdStages

# LogitUtilityStage = LogitChoiceStage ∘ UtilityStage: the general
# state-dependent discrete choice. The destination payoff u(cell) enters V
# through the UtilityStage; only the origin-dependent cost lives on the logit.

@testset "LogitUtilityStage — equals the manual LogitChoiceStage ∘ UtilityStage" begin
    layout = GriddedLayout(
        :income => Discrete([0.6, 1.4]),
        :location => Discrete([:A, :B, :C]),
    )
    ε = 0.7
    C = [0.0 0.4 0.9; 0.4 0.0 0.4; 0.9 0.4 0.0]
    payoff(; location) = location === :C ? 0.5 : 0.0

    packaged = LogitUtilityStage(layout;
        axis = :location, cost_matrix = C, utility = payoff, ε = ε)
    manual = LogitChoiceStage(layout; axis = :location, cost_matrix = C, ε = ε) ∘
             UtilityStage(layout; utility = payoff)

    @test packaged isa ChainStage

    V_end = randn(2, 3)
    @test backward!(packaged, copy(V_end), NamedTuple()) ==
          backward!(manual, copy(V_end), NamedTuple())

    # The same equality at a STATE-dependent payoff, which reads the off-choice `:income` axis
    # as well as the destination: the packaged stage has to hand its UtilityStage the whole cell.
    dest_value(; location, income) = location === :B ? 0.8 * income :
                                     location === :C ? 0.6 / income : 0.0
    packaged_sd = LogitUtilityStage(layout;
        axis = :location, cost_matrix = C, utility = dest_value, ε = ε)
    manual_sd = LogitChoiceStage(layout; axis = :location, cost_matrix = C, ε = ε) ∘
                UtilityStage(layout; utility = dest_value)
    @test backward!(packaged_sd, copy(V_end), NamedTuple()) ==
          backward!(manual_sd, copy(V_end), NamedTuple())
end

@testset "LogitChoiceStage — a pairwise cost reads `before` and `after` off the axis grid" begin
    layout = GriddedLayout(:location => Discrete([0.0, 1.0, 2.0]))
    ε      = 0.8
    moving = LogitChoiceStage(layout; axis = :location, ε = ε,
                              cost_matrix = (; before, after) -> 0.1 * (after - before)^2)
    C      = [0.1 * (a - b)^2 for a in 0.0:2.0, b in 0.0:2.0]     # C[dest, origin]
    seated = LogitChoiceStage(layout; axis = :location, cost_matrix = C, ε = ε)

    V_end = [0.3, 1.1, 0.7]
    @test moving.kernel.eψC.field.data ≈ exp.(.-C ./ ε)
    @test backward!(moving, copy(V_end), NamedTuple()) ≈
          backward!(seated, copy(V_end), NamedTuple())

    # The same pairwise cost at a scale read from `env`, which resolves where the fill runs.
    from_env = LogitChoiceStage(layout; axis = :location, ε = FromEnv(:ε),
                                cost_matrix = (; before, after) -> 0.1 * (after - before)^2)
    @test backward!(from_env, copy(V_end), (; ε = ε)) ≈ backward!(seated, copy(V_end), NamedTuple())
end

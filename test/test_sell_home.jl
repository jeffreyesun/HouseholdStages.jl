using Test
using HouseholdStages
include("readers.jl")

# Same housing layout convention as test_buy_home.jl: :h index 1 is the renter
# level, indices ≥ 2 are owned sizes.
function _sell_layout(; n_w = 3, h_levels = [0.0, 1.0, 2.0])
    return GriddedLayout(
        :wealth => GriddedContinuous(collect(range(0.0, 1.0; length = n_w))),
        :h => Discrete(h_levels),
    )
end


@testset "SellHomeStage — owners choose keep vs sell, renters pass through" begin
    layout = _sell_layout()
    stage = SellHomeStage(layout; axis = :h)
    n_w, n_h = axissize.(layout.axes)

    # Renting (index 1) strictly dominates ⇒ every owner sells.
    V_end = zeros(n_w, n_h)
    V_end[:, 1] .= 1.0
    V_start = copy(backward!(stage, V_end, nothing))
    @test all(V_start .== 1.0)             # owners take the renter value; renters keep it

    pol = reshape(chosen_level(stage, :h), n_w, n_h)
    @test all(pol .== 0.0)                 # everyone lands on the renter size

    # Keeping (own size) strictly dominates ⇒ no owner sells.
    V_end2 = zeros(n_w, n_h)
    V_end2[:, 2] .= 1.0
    V_end2[:, 3] .= 1.0
    backward!(stage, V_end2, nothing)
    pol2 = reshape(chosen_level(stage, :h), n_w, n_h)
    @test all(pol2[:, 1] .== 0.0)          # renters stay renters
    @test all(pol2[:, 2] .== 1.0)          # owners keep their own size
    @test all(pol2[:, 3] .== 2.0)
end

@testset "SellHomeStage — gate: an owner can only keep or become a renter" begin
    layout = _sell_layout()
    stage = SellHomeStage(layout; axis = :h)
    n_w, n_h = axissize.(layout.axes)

    # Size 3 (index 3) looks best, but an owner of size 2 may NOT switch to it —
    # only {keep size 2, sell → renter} are available.
    V_end = zeros(n_w, n_h)
    V_end[:, 3] .= 10.0
    V_end[:, 2] .= 0.2
    V_end[:, 1] .= 0.5
    backward!(stage, V_end, nothing)

    pol = reshape(chosen_level(stage, :h), n_w, n_h)
    # Owner of size 2: sell (→ the renter level, value 0.5) beats keep (0.2), and size 3 is barred.
    @test all(pol[:, 2] .== 0.0)
    # The owner's value is the better of keep/sell, never the unreachable 10.0.
    V_start = reshape(stage.scratch.V_start, n_w, n_h)
    @test all(V_start[:, 2] .== 0.5)
end

@testset "SellHomeStage — forward: sellers collapse to renter slice, mass conserved" begin
    layout = _sell_layout()
    stage = SellHomeStage(layout; axis = :h)
    n_w, n_h = axissize.(layout.axes)

    V_end = zeros(n_w, n_h)
    V_end[:, 1] .= 1.0          # renting dominates ⇒ all owners sell
    backward!(stage, V_end, nothing)

    Λ_start = zeros(n_w, n_h)
    Λ_start[1, 2] = 0.3         # owner of size 2
    Λ_start[2, 3] = 0.5         # owner of size 3
    Λ_start[1, 1] = 0.2         # an existing renter
    Λ_end = copy(forward!(stage, Λ_start))

    @test sum(Λ_end) ≈ 1.0 atol = 1e-12
    @test sum(Λ_end[:, 2:end]) ≈ 0.0 atol = 1e-12   # nobody owns after a full sell-off
    @test Λ_end[1, 1] ≈ 0.3 + 0.2 atol = 1e-12      # size-2 seller + existing renter, same wealth row
    @test Λ_end[2, 1] ≈ 0.5 atol = 1e-12            # size-3 seller, its wealth row
end

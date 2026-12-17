module EltypeContractTest

# The eltype contract: a block's arithmetic eltype, its layout's precision, and
# the invariant `primal_eltype(eltype(stage)) === eltype(layout)`; the lifts; and relocation, which
# never retypes. Runs over the shared registry (stage_cases.jl).

using Test
using HouseholdStages
using ForwardDiff
using Adapt
using HouseholdStages: primal_eltype, MoveTo, kernel_scratch

const HS = HouseholdStages

include("device_walk.jl")
include("stage_cases.jl")

@testset "eltype(stage) — the arithmetic eltype, on every stage kind" begin
    for (name, build) in CASES
        stage, V_end, Λ_start, env = build()
        @test eltype(stage) === Float64
        @test eltype(stage) === eltype(V_start_buffer(stage))
        tangent_grade(stage) === :wrong_object && continue          # a hard argmax refuses the Dual rebuild
        lifted = HS.with_eltype(stage, ForwardDiff.Dual{Nothing, Float64, 1})
        @test eltype(lifted) === ForwardDiff.Dual{Nothing, Float64, 1}
        @test primal_eltype(eltype(lifted)) === Float64
    end
end

@testset "grids stay primal under a Dual lift, for every kernel plan" begin
    lay = GriddedLayout(:k => GriddedContinuous([0.0, 1.0, 2.0, 3.0]))
    d   = DeterministicContinuousStage(lay; axis = :k, destination = (; k) -> 0.5k + 1)
    dl  = HS.with_eltype(d, ForwardDiff.Dual{Nothing, Float64, 1})
    @test eltype(dl.scratch.kernel_scratch.dest_grid) === Float64        # the interp plan, not Dual
    ca  = ContinuousArgmaxStage(lay; axis = :k, reward = (; before, after) -> -(after - 0.5before)^2)
    cal = HS.with_eltype(ca, ForwardDiff.Dual{Nothing, Float64, 1})
    @test eltype(cal.scratch.kernel_scratch.dest_grid) === Float64
    @test eltype(cal.cache.end_grid) === eltype(cal.scratch.kernel_scratch.dest_grid)   # one axis, one type
end

@testset "lift_jacobian's primal follows the block" begin
    lay = GriddedLayout(:z => Discrete([0.5, 1.5]))
    s   = MarkovStage(lay; axis = :z, transition_matrix = [0.7 0.3; 0.3 0.7])
    @test primal_eltype(eltype(HS.lift_jacobian(s))) === Float64
end

@testset "to_device relocates and never retypes: an eltype-parameterised adaptor is refused by name" begin
    lay = GriddedLayout(:k => GriddedContinuous([0.0, 1.0, 2.0, 3.0]))
    d   = DeterministicContinuousStage(lay; axis = :k, destination = (; k) -> 0.5k + 1)
    backward!(d, zeros(4), NamedTuple())
    @test_throws "names an eltype" to_device(d, Array{Float32})
    @test_throws "names an eltype" MoveTo(Array{Float32})
    @test_throws "names an eltype" adapt(MoveTo(Array{Float64}), d)
    @test to_device(d, Array) isa DeterministicContinuousStage                     # the bare adaptor
    @test eltype(to_device(d, Array).kernel.lo) === Int32                             # indices untouched
end

@testset "composition — a block is homogeneous or it does not exist" begin
    lay   = GriddedLayout(:z => Discrete([0.5, 1.5]), :g => Discrete([1]))
    lay32 = HS.with_eltype(lay, Float32)
    P     = [0.7 0.3; 0.3 0.7]
    a     = MarkovStage(lay; axis = :z, transition_matrix = P)
    b32() = MarkovStage(lay32; axis = :z, transition_matrix = P)
    c32() = TimeDiscountingStage(lay32; β = 0.96)
    D     = ForwardDiff.Dual{Nothing, Float64, 1}

    # Two precisions cannot meet: the components' eltypes differ, and where two layouts differ only in
    # precision the layout checks say so by name.
    @test_throws "must share one eltype" a ∘ b32()
    @test_throws "differ only in precision" HS.assert_regrid_invariant(a.spec, lay, lay32)
    @test occursin("differ only in precision", HS._layout_mismatch_hint(lay, lay32))
    @test eltype(b32() ∘ c32()) === Float32

    # Two arithmetic eltypes over one layout cannot meet either: a lifted component beside a plain one.
    @test_throws "must share one eltype" HS.with_eltype(a, D) ∘ a
    @test_throws "must share one eltype" product(HS.with_eltype(a, D), a; axis = :g)

    # `product` keeps its factors' eltype rather than rebuilding at Float64.
    p32 = product(b32(), c32(); axis = :g)
    @test eltype(p32) === Float32
    @test all(s -> eltype(s) === Float32, p32.buffer.components)
    @test eltype(p32.buffer.V_fused) === Float32
end

@testset "precision on the layout — declared once, carried by everything built on it" begin
    l32 = GriddedLayout(Float32, :k => GriddedContinuous([0.0, 1.0, 2.0, 3.0]), :z => Discrete([0.5, 1.5]),
                        :n => Discrete([1, 2]))
    @test eltype(l32) === Float32
    @test eltype(GriddedLayout(:k => GriddedContinuous([0.0, 1.0]))) === Float64
    @test eltype(axis_grid(l32, :k)) === Float32 && eltype(axis_grid(l32, :z)) === Float32
    @test eltype(axis_grid(l32, :n)) === Int                                   # integer levels untouched
    @test l32 != HS.with_eltype(l32, Float64) && HS.with_eltype(HS.with_eltype(l32, Float64), Float32) == l32
    @test_throws "collide" GriddedLayout(Float32, :z => Discrete([1.0, 1.0 + 1e-9]))
    @test_throws "declares no precision" eltype(HS.AbstractLayout)

    # The kwarg sugar and `∘` — the route every example takes — give a Float32 block at every leaf.
    lay = GriddedLayout(Float32, :wealth => GriddedContinuous(0.0, 4.0, 5), :income => Discrete([0.7, 1.2]))
    hh  = MarkovStage(lay; axis = :income, transition_matrix = [0.9 0.1; 0.2 0.8]) ∘
          IncomeStage(lay) ∘
          ConsumptionSavingsStage(lay; β = 0.96, utility = (; c) -> log(c))
    @test eltype(hh) === Float32
    @test all(s -> eltype(s) === Float32, hh.buffer.stages)
    @test primal_eltype(eltype(hh)) === eltype(lay)
    res = solve_steady_state_given_env!(hh, (; r = 0.02, w = 1.0))
    @test eltype(res.V) === Float32 && eltype(res.Λ) === Float32

    # Composites and the population seed follow the layout too.
    spec = HS.MarkovStageSpec(; axis = :income, transition_matrix = [0.9 0.1; 0.2 0.8]) ∘
           HS.UtilityStageSpec(; utility = 1.0)
    @test eltype(HS.bundle(spec, lay, lay)) === Float32
    @test eltype(masses(uniform_distribution(lay))) === Float32
    @test eltype(AdvanceAgeStage(GriddedLayout(Float32, :age => Discrete([1, 2, 3])))) === Float32
    @test eltype(ForgetfulSumStage(lay; axis = :income)) === Float32
    lex = GriddedLayout(Float32, :wealth => GriddedContinuous(0.0, 4.0, 5), :exiting => Discrete([0]))
    @test eltype(ExogenousExit(lex; survival = 0.9, bequest = 0.0)) === Float32

    # The explicit override must carry the layout's precision as its primal.
    mspec = HS.MarkovStageSpec(; axis = :income, transition_matrix = [0.9 0.1; 0.2 0.8])
    @test_throws "the layout declares Float32" MarkovStage(mspec, lay, lay, Float64)
    @test eltype(MarkovStage(mspec, lay, lay, ForwardDiff.Dual{Nothing, Float32, 1})) ===
          ForwardDiff.Dual{Nothing, Float32, 1}

    # A lift keeps the precision; `with_precision` changes it and round-trips.
    @test_throws "a lift keeps the precision" HS.with_eltype(hh, Float64)
    hh64 = HS.with_precision(hh, Float64)
    @test eltype(hh64) === Float64 && eltype(start_layout(hh64)) === Float64
    @test eltype(HS.with_precision(hh64, Float32)) === Float32
    @test primal_eltype(eltype(HS.lift_jacobian(hh))) === Float32

    # Blocks of two precisions cannot be composed.
    a64 = MarkovStage(HS.with_eltype(lay, Float64); axis = :income, transition_matrix = [0.9 0.1; 0.2 0.8])
    @test_throws "must share one eltype" a64 ∘ IncomeStage(lay)
end

@testset "a Float32 block holds no second float type: every stored float, arrays and scalars" begin
    for (name, build) in CASES
        stage, V_end, Λ_start, env = build()
        s32 = HS.with_precision(stage, Float32)
        @test eltype(s32) === Float32
        backward!(s32, Float32.(V_end), env)
        forward!(s32, Float32.(Λ_start))
        floats = [x for x in reachable_arrays(s32; scalars = true)
                  if (x isa AbstractArray && eltype(x) <: AbstractFloat) || x isa AbstractFloat]
        stray = [x for x in floats if (x isa AbstractArray ? eltype(x) : typeof(x)) !== Float32]
        @test isempty(stray)
        isempty(stray) || @info "stray floats in $name" typeof.(stray)
    end
end

@testset "the continuous-θ solvers run at the model's precision" begin
    for (name, build) in CASES
        occursin("MeanPreservingSpread", name) || occursin("GaussianLoading", name) || continue
        stage, V_end, Λ_start, env = build()
        s32 = HS.with_precision(stage, Float32)
        backward!(stage, copy(V_end), env)
        backward!(s32, Float32.(V_end), env)
        θ64, θ32 = persisted(stage).θstar, persisted(s32).θstar
        @test eltype(θ32) === Float32
        # Measured on the registry cases with a genuine Float32 solve: the spread policy agrees to
        # 1.5e-6, the loading policy to 3.9e-4 (its first-order condition is a banded sum whose
        # Float32 cancellation noise is ~1e-4), and both values to better than 1e-7 relative.
        @test maximum(abs.(Float64.(θ32) .- θ64)) <= 1e-3 * max(1.0, maximum(abs.(θ64)))
        @test maximum(abs.(Float64.(V_start_buffer(s32)) .- V_start_buffer(stage))) <=
              1e-6 * max(1.0, maximum(abs.(V_start_buffer(stage))))
    end
    # The solver's own arithmetic, not just its stored result, is at the precision: a Float32 cell
    # solve returns a Float32 policy and its probes are Float32.
    grid = Float32.(collect(range(0.0, 2.0; length = 9)))
    col  = Float32.(-(grid .- 1.0f0) .^ 2)
    row = HS.SpreadRow()
    op   = HS.ThetaSolveOp(row, row, (θ; env) -> 0.5f0 * θ^2, nothing, nothing, 0.0f0, 0.8f0, 12)
    v, θ = HS._θ_solve_cell(op, col, 1.0f0, grid, Float32)
    @test θ isa Float32 && v isa Float32
    @test HS._θ_derivs(row, col, 1.0f0, 0.3f0, grid)[1] isa Float32
    @test HS._gs_gather_cell(col, 1.0f0, 0.3f0, grid) isa Float32
end

@testset "the `:fd` derivative services run at the block's own precision" begin
    lay = GriddedLayout(Float32, :wealth => GriddedContinuous(0.0, 4.0, 5), :income => Discrete([0.7, 1.2]))
    hh  = MarkovStage(lay; axis = :income, transition_matrix = [0.9 0.1; 0.2 0.8]) ∘
          IncomeStage(lay) ∘
          ConsumptionSavingsStage(lay; β = 0.96, utility = (; c) -> log(c))
    blk = moments_at_end(hh; K = :wealth)
    env = (; r = 0.02, w = 1.0)

    # The `:fd` lanes rebuild the block, so they must rebuild it at its own precision: a lift that
    # changed the precision is refused, and a Float64 container would widen the result. This pins the
    # plumbing — that the services run at all on a Float32 block, and the element types they hand
    # back. The fixture's own derivatives are far below `lambda_tol`, so their values mean nothing.
    J = compute_fake_news_ssj(blk, env, 4; inputs = (:r,), mode = :fd, h = 1f-3)
    @test J isa Matrix{Float32} && all(isfinite, J)
    ∂ = compute_steady_state_gradient(blk, env; inputs = (:r,), h = 1f-3)
    @test ∂[(:r, :K)] isa Float32 && isfinite(∂[(:r, :K)])

    # §6.2 item 3 governs the step like every other quantity a solver is handed: the default is at
    # the precision, and a wider one is refused unless `allow_wide_step` asks for the wider
    # arithmetic. `:dual` carries no step, so a wide one there is read by nobody.
    @test HS._default_fd_step(blk) === 1f-4
    @test compute_fake_news_ssj(blk, env, 4; inputs = (:r,), mode = :fd) isa Matrix{Float32}
    @test_throws ArgumentError compute_fake_news_ssj(blk, env, 4; inputs = (:r,), mode = :fd, h = 1e-3)
    @test compute_fake_news_ssj(blk, env, 4; inputs = (:r,), mode = :fd, h = 1e-3,
                                allow_wide_step = true) isa Matrix{Float32}
    @test compute_fake_news_matrix(blk, env, 4; inputs = (:r,), mode = :fd, h = 1e-3,
                                   allow_wide_step = true) isa Matrix{Float64}
end

end # module

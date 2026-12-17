# Stage case registry: one builder per stage class, each returning `(stage, V_end, Λ_start, env)`.
# Shared by the relocation battery (test_device_move.jl) and the kernel contract battery
# (test_kernel_contract.jl), which run in the same module scope.

# MarkovStage — DenseKernel over a matrix field.
function build_markov()
    P      = [0.7 0.3; 0.3 0.7]
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]))
    (MarkovStage(layout; axis = :z, transition_matrix = P), [1.0, 2.0], [0.4, 0.6], NamedTuple())
end

# MarkovStage between layouts that DIFFER — the transition marginalizes `:z` away, so the stage's
# start layout carries the axis at size 2 and its end layout at size 1. Everything else in the roster
# is built through the one-layout sugar, which makes a stage's two layouts the same object; a
# relocation that carried them across in the wrong order would then be indistinguishable from a
# correct one. This is the case that tells them apart.
function build_markov_marginalize()
    start_layout = GriddedLayout(:z => Discrete([0.5, 1.5]))
    end_layout   = GriddedLayout(:z => Discrete([0.0]))
    stage = MarkovStage(start_layout, end_layout; axis = :z, transition_matrix = ones(1, 2))
    (stage, [3.0], [0.4, 0.6], NamedTuple())
end

# LogitChoiceStage — LogitChoiceKernel (a contained DenseKernel + the two softmax buffers).
function build_logit()
    layout = GriddedLayout(:a => Discrete([1, 2]))
    stage  = LogitChoiceStage(layout; axis = :a, cost_matrix = [0.0 0.5; 0.5 0.0], ε = 0.5)
    (stage, [1.0, 2.0], [0.4, 0.6], NamedTuple())
end

# ArgmaxStage — ScatterKernel over a DestinationField, plus the reward face in `scratch.U`.
function build_argmax()
    layout = GriddedLayout(:k => Discrete([1, 2, 3, 4]))
    reward = [i == j ? 0.0 : -1.0 for i in 1:4, j in 1:4]
    stage  = ArgmaxStage(layout; reward = reward, axis = :k)
    (stage, [0.4, 0.1, 0.9, 0.2], [0.1, 0.2, 0.3, 0.4], NamedTuple())
end

# ContinuousArgmaxStage — InterpKernel, a lowered closure source in scratch, the cache grid, and
# the extension's lazily-seated `Ref{Any}` device slot.
function build_continuous_argmax()
    grid   = collect(range(0.0, 10.0; length = 21))
    layout = GriddedLayout(:a => GriddedContinuous(grid))
    stage  = ContinuousArgmaxStage(layout;
        reward = (; before, after) -> -0.5 * (after - (0.5 * before + 1.0))^2, axis = :a)
    Λ = fill(1 / 21, 21)
    (stage, [-0.05 * (g - 5.0)^2 for g in grid], Λ, NamedTuple())
end

# DeterministicContinuousStage — InterpKernel + an env-dependent destination ScalarField.
function build_deterministic_continuous()
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0, 4.0]),
        :income => Discrete([0.6, 1.0, 1.4]),
    )
    stage = DeterministicContinuousStage(layout;
        destination = (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income,
        axis = :wealth)
    Λ = fill(1 / 15, 5, 3)
    (stage, reshape(Float64.(1:15), 5, 3), Λ, (r = 0.03, w = 1.0))
end

# UtilityStage — a dep-closure ScalarField (compact buffer, broadcast shape).
function build_utility()
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0]),
        :income => Discrete([0.5, 1.0]),
    )
    stage = UtilityStage(layout; utility = (; wealth, env) -> wealth + env.bonus)
    (stage, zeros(3, 2), fill(1 / 6, 3, 2), (bonus = 10.0,))
end

# UtilityStage with an env-resolved array payoff — the `ScalarField{Any}` re-inference path.
function build_utility_fromenv()
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0]))
    stage  = UtilityStage(layout; utility = FromEnv(:u))
    (stage, zeros(3), fill(1 / 3, 3), (u = [0.5, 1.5, 2.5],))
end

# EntryStage — EntryKernel (a mutable `Any` slot) + the entry ScalarField.
function build_entry()
    layout = GriddedLayout(:x => Discrete([1, 2, 3]))
    (EntryStage(layout; entry = [0.1, 0.2, 0.3]), zeros(3), [0.2, 0.5, 0.3], NamedTuple())
end

# EntryStage with an env-resolved array inflow — the second `ScalarField{Any}` path.
function build_entry_fromenv()
    layout = GriddedLayout(:x => Discrete([1, 2, 3]))
    (EntryStage(layout; entry = FromEnv(:g)), zeros(3), [0.2, 0.5, 0.3], (g = [0.05, 0.05, 0.9],))
end

# TimeDiscountingStage — PointwiseScale over two `ScalarField`s at the buffer eltype.
function build_time_discounting()
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]))
    (TimeDiscountingStage(layout; β = 0.96), [1.0, 2.0], [0.4, 0.6], NamedTuple())
end

# MixingStage — MixingKernel (two seated DenseKernels + the frozen θ* policy); `sourced` makes both
# parameters sources — `K_A` a closed-form env closure and `cost_scale` a per-cell dep closure
# reading `env` — so the matrix refills through the kernel's field pair and the scale through
# scratch.
function build_mixing(; sourced = false)
    K_B    = [0.4 0.3 0.2; 0.4 0.4 0.4; 0.2 0.3 0.4]
    layout = GriddedLayout(:x => Discrete([1.0, 2.0, 3.0]))
    stage  = sourced ?
        MixingStage(layout; axis = :x,
                    K_A = (; env) -> [1 - env.p env.p 0.0;
                                      env.p 1 - env.p 0.0;
                                      0.0 0.0 1.0],
                    K_B = K_B, cost_scale = (; x, env) -> (0.4 + 0.1x) * env.p) :
        MixingStage(layout; axis = :x, K_A = [0.9 0.1 0.0; 0.1 0.8 0.1; 0.0 0.1 0.9],
                    K_B = K_B, cost_scale = inv(2.0))
    env    = sourced ? (; p = 0.5) : NamedTuple()
    (stage, [4.0, 1.0, 2.0], [0.2, 0.5, 0.3], env)
end

# MeanPreservingSpreadStage — GaussianRowKernel over SpreadRow + the plan's axis grid; `cell_scale`
# carries the scale along the operative axis through a dep closure reading `env`, so both
# `ScalarField` routes refill through the walk.
function build_mean_preserving_spread(; cell_scale = false)
    xs     = collect(0.0:0.5:10.0)
    layout = GriddedLayout(:x => GriddedContinuous(xs))
    stage  = cell_scale ?
        MeanPreservingSpreadStage(layout; axis = :x, θ_max = 2.0,
                                  cost_scale = (; x, env) -> env.λ * (1 + 0.05x),
                                  cost = (θ; env) -> θ^2) :
        MeanPreservingSpreadStage(layout; axis = :x, θ_max = 2.0,
                                  cost = (θ; env) -> env.λ * θ^2)
    V_end  = @. 2.0 * exp(-(xs - 5.0)^2 / 4.0)
    (stage, V_end, fill(1 / length(xs), length(xs)), (λ = 0.05,))
end

# GaussianLoadingStage — GaussianRowKernel over LoadingRow + the plan's axis grid; `cell_scale`
# resolves the scale from a `FromEnv`, filling the open `ScalarField` slot on the walk.
function build_gaussian_loading(; cell_scale = false)
    ws     = collect(0.5:0.25:8.0)
    layout = GriddedLayout(:wealth => GriddedContinuous(ws))
    stage  = cell_scale ?
        GaussianLoadingStage(layout; axis = :wealth, anchor = 1.02, increment_mean = 0.03,
                             increment_sd = 0.2, cost_scale = FromEnv(:λ),
                             cost = (θ; env) -> θ^2) :
        GaussianLoadingStage(layout; axis = :wealth, anchor = 1.02, increment_mean = 0.03,
                             increment_sd = 0.2, cost = (θ; env) -> 0.01 * θ^2)
    (stage, sqrt.(ws), fill(1 / length(ws), length(ws)),
     cell_scale ? (λ = 0.01,) : NamedTuple())
end

# ChainStage — a ChainStageBuffer of two leaves; the buffer owns no tensors of its own.
function build_chain()
    P      = [0.7 0.3; 0.3 0.7]
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]))
    chain  = MarkovStage(layout; axis = :z, transition_matrix = P) ∘
             TimeDiscountingStage(layout; β = 0.96)
    (chain, [1.0, 2.0], [0.4, 0.6], NamedTuple())
end

# ProductStage — a ProductStageBuffer, the one combinator buffer owning fused V/Λ tensors.
function build_product()
    P      = [0.7 0.3; 0.3 0.7]
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]), :group => Discrete([1]))
    s      = MarkovStage(layout; axis = :z, transition_matrix = P)
    ps     = product(s, s; axis = :group)
    (ps, reshape(collect(range(-1.0, 1.0; length = 4)), 2, 2), fill(0.25, 2, 2), NamedTuple())
end

# A MarkovStage carrying moments — the ordinary primitive buffer, one seated field per moment on the stage.
function build_with_moments()
    P      = [0.7 0.3; 0.3 0.7]
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]))
    stage  = with_moments(MarkovStage(layout; axis = :z, transition_matrix = P);
                          Z = at_end(:z), Z_start = at_start(:z; by = :z),
                          s = at_end((; z, env) -> z * env.scale))
    (stage, [1.0, 2.0], [0.4, 0.6], (; scale = 2.0))
end

const CASES = [
    ("MarkovStage",                  build_markov),
    ("MarkovStage (marginalizing)",   build_markov_marginalize),
    ("LogitChoiceStage",             build_logit),
    ("ArgmaxStage",                  build_argmax),
    ("ContinuousArgmaxStage",        build_continuous_argmax),
    ("DeterministicContinuousStage", build_deterministic_continuous),
    ("UtilityStage",                 build_utility),
    ("UtilityStage (FromEnv array)", build_utility_fromenv),
    ("EntryStage",                   build_entry),
    ("EntryStage (FromEnv array)",   build_entry_fromenv),
    ("TimeDiscountingStage",         build_time_discounting),
    ("MixingStage",                  build_mixing),
    ("MixingStage (sourced)",        () -> build_mixing(sourced = true)),
    ("MeanPreservingSpreadStage",    build_mean_preserving_spread),
    ("MeanPreservingSpreadStage (cell cost_scale)", () -> build_mean_preserving_spread(cell_scale = true)),
    ("GaussianLoadingStage",         build_gaussian_loading),
    ("GaussianLoadingStage (cell cost_scale)",      () -> build_gaussian_loading(cell_scale = true)),
    ("ChainStage",                   build_chain),
    ("ProductStage",                 build_product),
    ("MarkovStage (with_moments)",   build_with_moments),
]


"""
HouseholdStages — household blocks for heterogeneous-agent models as compositions of stages.

A stage is one step of a period: a transition kernel between two gridded layouts with a `backward!`
sweep on the value function and a `forward!` sweep on the distribution. Leaves (`MarkovStage`,
`ArgmaxStage`, `ContinuousArgmaxStage`, `LogitChoiceStage`, `UtilityStage`, …) compose in time with
`∘` and in parallel with `⊕`; `with_moments` attaches the moments a block reports; the outer loop
solves steady states, transition paths and sequence-space Jacobians (`compute_fake_news_ssj`,
`envelope_fake_news`), and `with_eltype`/`to_device` rebuild a block at another eltype or on a GPU.
"""
module HouseholdStages

# The household layer of heterogeneous-agent macro models, built by composing stages. A stage is a
# transition operator with two sweeps: `backward!` on a value function `V`, `forward!` on a
# distribution `Λ`. `∘` composes stages in time, `⊕` runs them in parallel.

using Adapt: Adapt, adapt
using ForwardDiff: ForwardDiff, Dual

export
    # Layout
    AxisRep, GriddedContinuous, Discrete,
    AbstractLayout, GriddedLayout,
    axis_position, axisnames, axissize, axisvalues, axis_grid,
    layout_size, cells, cell_array, drop_axis, resize_axis, grow_axis,
    # Stage-parameter env resolution
    resolve, FromEnv,
    # Preference building blocks
    u_crra, CRRA, marginal, marginal_inverse,
    # Heterogeneity fields
    ScalarField,
    # Stage interface
    AbstractStage, AbstractStageSpec, AbstractPrimitiveStageSpec,
    AbstractAxisStageSpec, AbstractPointwiseStageSpec, AbstractStageBuffer,
    backward!, forward!, persisted,
    V_start_buffer, Λ_end_buffer,
    start_layout, end_layout, layout, interiors, components,
    operative_axis, operative_dim, tangent_grade,
    bundle, @definestage,
    # Solve ops — what a leaf's backward pass runs
    inputs, granularity, run_op!, solve_op, reseat!, fields, kernel_field,
    # Stage dependency machinery
    static_env_deps, effective_env_slice, env_keys, validate_env,
    env_schema, make_env,
    # Concrete stages (bundled types only — Spec/Buffer are internal)
    MarkovStage,
    ArgmaxStage, ContinuousArgmaxStage, LogitChoiceStage,
    MigrationStage, SectorSwitchingStage,
    BuyHomeStage, SellHomeStage,
    DeterministicContinuousStage,
    WealthChangeStage,
    IncomeStage,
    AssetPriceChangeStage,
    ConsumptionSavingsStage,
    ForgetfulSumStage,
    IdentityStage,
    UtilityStage,
    PointwiseScaleStage,
    TimeDiscountingStage,
    ReproductionStage,
    EntryStage,
    ExogenousExit, EndogenousExit, LogitEndogenousExit,
    AdvanceAgeStage,
    BorrowingConstraintStage,
    LogitUtilityStage,
    GaussianLoadingStage,
    MeanPreservingSpreadStage,
    MixingStage, RetentionStage, SearchMatchingStage,
    DefaultStage, DirectedSearchStage,
    # Composition in time — `∘`
    ChainStage,
    # Direct sum — `⊕`
    ProductStage, product, ⊕, replicate_across,
    # Populations — representations of a distribution
    AbstractPopulation, GriddedPopulation, masses, as_population,
    uniform_distribution, expectation,
    # Moments — attached per-stage, read off the last forward sweep
    MomentSpec, at_start, at_end, moments, moment_names, compute_moments!,
    with_moments, moments_at_end, moments_at_start, consumption,
    integrand, policy, integrands, policies,
    # Sequence-space Jacobians (the fake-news algorithm)
    expectation_vectors, build_F, J_from_F, compute_fake_news_ssj, compute_fake_news_matrix,
    envelope_fake_news, envelope_battery, SS_PRECONDITION_TOL,
    # Lifts
    lift_jacobian, with_eltype, with_precision,
    backward_adjoint!, forward_adjoint!,
    to_device, to_host,
    # Outer-loop computation surface
    solve_vfi_steady_state_given_env!,
    solve_lambda_steady_state_given_env!,
    solve_steady_state_given_env!,
    solve_transition_given_env_path!,
    simulate_paths,
    compute_steady_state_gradient, compute_direct_ssj

include("layouts/abstract.jl")
include("layouts/gridded_layout.jl")
include("sources/sources.jl")
include("fields/field.jl")
include("fields/stratified.jl")
include("fields/interpolations.jl")
include("populations/population.jl")
include("kernels/kernel.jl")
include("kernels/pointwise_scale.jl")
include("kernels/entry_kernel.jl")
include("kernels/dense_kernel.jl")
include("kernels/logit_kernel.jl")
include("kernels/mixing_kernel.jl")
include("kernels/scatter_kernel.jl")
include("kernels/interp_kernel.jl")
include("kernels/gaussian_row_kernel.jl")
include("stages/abstract.jl")
include("stages/primitive/markov_along.jl")
include("stages/primitive/argmax.jl")
include("stages/primitive/continuous_argmax.jl")
include("stages/primitive/theta_solve.jl")
include("stages/primitive/mixing.jl")
include("stages/primitive/mean_preserving_spread.jl")
include("stages/primitive/gaussian_loading.jl")
include("stages/primitive/logit_choice.jl")
include("stages/primitive/deterministic_continuous.jl")
include("stages/primitive/identity_stage.jl")
include("stages/primitive/utility.jl")
include("stages/primitive/pointwise_scale.jl")
include("stages/primitive/time_discounting.jl")
include("stages/primitive/entry.jl")
include("combinators/composition.jl")
include("combinators/direct_sum.jl")
include("moments/moments.jl")
include("moments/attach.jl")
include("stages/derived/forgetful_sum.jl")
include("stages/derived/migration.jl")
include("stages/derived/sector_switching.jl")
include("stages/derived/gating.jl")
include("stages/derived/buy_home.jl")
include("stages/derived/sell_home.jl")
include("stages/derived/consumption_savings.jl")
include("stages/derived/wealth_change.jl")
include("stages/derived/income.jl")
include("stages/derived/asset_price_change.jl")
include("stages/derived/advance_age.jl")
include("stages/derived/reproduction.jl")
include("stages/derived/borrowing_constraint.jl")
include("stages/derived/logit_utility.jl")
include("stages/derived/retention.jl")
include("stages/derived/search_matching.jl")
include("stages/derived/default_choice.jl")
include("stages/derived/directed_search.jl")
include("stages/derived/exit.jl")
include("lifts/jacobian.jl")
include("lifts/gpu.jl")
include("outer_loop/sequence_space.jl")
include("outer_loop/envelope_fake_news.jl")
include("outer_loop/outer_loop_internal.jl")
include("outer_loop/simulate_paths.jl")
include("outer_loop/outer_loop.jl")
include("helper/preferences.jl")

end # module HouseholdStages

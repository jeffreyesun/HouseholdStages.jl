# Stage protocol #
#================#
# The stage supertype, its traits, `@definestage`, the leaf constructor and runner, and the env
# machinery.

"Pure stage configuration. Layout-free; one struct per stage class."
abstract type AbstractStageSpec end

"A leaf stage's spec, the class `@definestage` builds a stage from between two layouts."
abstract type AbstractPrimitiveStageSpec <: AbstractStageSpec end

"A primitive spec whose transition acts along one named axis, held in a field `axis::Symbol`; its two boundary layouts may differ on that axis only, and it declares its own `tangent_grade`."
abstract type AbstractAxisStageSpec <: AbstractPrimitiveStageSpec end

"A primitive spec whose transition acts on no axis — a diagonal or affine map on the state space; its two boundary layouts must be equal, and its `tangent_grade` is `:exact`."
abstract type AbstractPointwiseStageSpec <: AbstractPrimitiveStageSpec end

"A composite's built state: its components, the layouts they span, the per-component construction data (`interiors`), and any tensors it fuses."
abstract type AbstractStageBuffer end

"A spec bundled with the buffers built between its two boundary layouts, and the moments seated on it. A leaf answers every operation from its own fields; a composite overrides the handful that read its buffer."
abstract type AbstractStage end

# Traits #
#--------#

"The axis a primitive stage's transition acts along, or `nothing` for a pointwise spec; a spec in neither class has no method."
operative_axis(spec::AbstractAxisStageSpec) = spec.axis
operative_axis(::AbstractPointwiseStageSpec) = nothing

function spec_type end
function stage_type end

"The stages of a chain, the factors of a product, `()` at a leaf."
components(::AbstractStageSpec) = ()
components(::AbstractStage)     = ()

_flatmap(f, xs) = mapreduce(f, (a, b) -> (a..., b...), xs; init = ())

"""
How exact a spec's derivatives are at a `Dual` eltype: `:exact` for a smooth map, `:exact_ae` for
kinks on a measure-zero set, `:wrong_object` for a hard integer policy; a composite takes the worst,
and an axis spec declares its own, with no fallback.
"""
tangent_grade(::AbstractPointwiseStageSpec) = :exact
tangent_grade(stage::AbstractStage) = tangent_grade(stage.spec)
_worst_grade(gs) = :wrong_object in gs ? :wrong_object : (:exact_ae in gs ? :exact_ae : :exact)

"Refuse at construction to rebuild a `:wrong_object` spec at a tangent-carrying eltype; the grade is read on every build."
function _assert_tangent_seatable(spec, ::Type{T}) where {T}
    grade = tangent_grade(spec)
    carries_tangents(T) && grade === :wrong_object &&
        error("$(typeof(spec)): a Dual-eltype rebuild would seat zero-tangent integer kernels; use a LogitChoiceStage or a continuous sibling.")
    return nothing
end

"Check the single-axis regrid invariant: the two boundary layouts agree on every axis but the spec's operative one."
function assert_regrid_invariant(spec, start_layout, end_layout)
    axisnames(start_layout) == axisnames(end_layout) || throw(ArgumentError("$(typeof(spec)): the two layouts must name the same axes in the same order, $(axisnames(start_layout)) against $(axisnames(end_layout))."))
    ax = operative_axis(spec)
    if ax === nothing
        start_layout == end_layout || throw(ArgumentError("$(typeof(spec)) has no operative axis, so its two layouts must be equal$(_layout_mismatch_hint(start_layout, end_layout))."))
    else
        drop_axis(start_layout, ax) == drop_axis(end_layout, ax) || throw(ArgumentError("$(typeof(spec)) may regrid only its operative axis `$ax`$(_layout_mismatch_hint(start_layout, end_layout))."))
    end
    return nothing
end

"The one eltype invariant, `primal_eltype(T) === eltype(layout)`: a stage carries its layout's precision or a `Dual` over it."
_assert_precision(spec, ::Type{T}, layout) where {T} = primal_eltype(T) === eltype(layout) ||
    error("$(typeof(spec)): buffer eltype $T has primal $(primal_eltype(T)) but the layout declares $(eltype(layout)); use `with_precision`.")

# Accessors #
#-----------#

"The layout a stage's `V_start` and `Λ_start` live on."
start_layout(stage::AbstractStage) = stage.start_layout

"The layout a stage's `V_end` and `Λ_end` live on; `start_layout` unless the stage regrids."
end_layout(stage::AbstractStage) = stage.end_layout

"Per component, the construction data it needs beyond the two layouts it spans."
interiors(::AbstractStage) = ()

"The stage's single layout, legal only when it does not regrid."
function layout(stage::AbstractStage)
    start_layout(stage) == end_layout(stage) || throw(ArgumentError("$(typeof(stage)) regrids, so it has no single layout; ask for `start_layout` or `end_layout`."))
    return start_layout(stage)
end

"The buffer `backward!` writes, which no adjoint touches; a composite's is its first component's, or its fused tensor."
V_start_buffer(stage::AbstractStage) = stage.scratch.V_start
"The buffer `forward!` writes, which no adjoint touches; a composite's is its last component's, or its fused tensor."
Λ_end_buffer(stage::AbstractStage)   = stage.scratch.Λ_end

Base.eltype(stage::AbstractStage) = eltype(V_start_buffer(stage))

"The arrays a leaf stores for a moment integrand to read off `cell`, by name."
persisted(::AbstractStage) = (;)

# Solve ops — what a leaf's `backward!` runs #
#--------------------------------------------#

"The payloads a solve op runs on, the written one first, read off `stage` by the leaf."
function inputs end

"How a solve op meets its payloads: `Val(:stratumwise)` runs it once per stratum of the operative axis, `Val(:whole)` once over whole payloads."
function granularity end

run_op!(op, payloads::Vararg{Any, K}; dims) where {K} = _run_op!(granularity(op), op, payloads...; dims)
_run_op!(::Val{:stratumwise}, op, payloads::Vararg{Any, K}; dims) where {K} = stratified!(op, payloads...; dims)
_run_op!(::Val{:whole}, op, payloads::Vararg{Any, K}; dims) where {K}       = op(payloads...)

struct PullBackOp end

inputs(::PullBackOp, stage, V_end) = (stage.scratch.V_start, stage.kernel, V_end, stage.scratch.kernel_scratch)
granularity(::PullBackOp) = Val(:whole)
(::PullBackOp)(V_start, kernel, V_end, ks) = backward!(V_start, kernel, V_end; scratch = ks)

solve_op(::AbstractStage, env) = PullBackOp()

"The fields a leaf refills before each solve."
fields(::AbstractStage) = ()

"Copy resolved field values into the kernel's own slots."
reseat!(::AbstractStage) = nothing

# Leaf stages #
#-------------#

"Define a leaf stage: its struct with the regrid check in the constructor, the three constructors a user calls, `spec_type`, `stage_type`, and the spec's docstring carried to the exported name."
macro definestage(stage_name, spec_name)
    spec_e, stg_e = esc(spec_name), esc(stage_name)
    return quote
        $spec_e <: AbstractAxisStageSpec && !hasfield($spec_e, :axis) &&
            error(string($spec_e, " is an AbstractAxisStageSpec with no `axis` field; name one, or define `operative_axis` for it."))
        struct $stg_e{Spec<:$spec_e, L1<:AbstractLayout, L2<:AbstractLayout, K, Sc, C, M} <: AbstractStage
            spec         :: Spec
            start_layout :: L1
            end_layout   :: L2
            kernel       :: K
            scratch      :: Sc
            cache        :: C
            moments      :: M

            function $stg_e(spec::$spec_e, start_layout::AbstractLayout, end_layout::AbstractLayout,
                            kernel, scratch, cache, moments::NamedTuple)
                assert_regrid_invariant(spec, start_layout, end_layout)
                return new{typeof(spec), typeof(start_layout), typeof(end_layout), typeof(kernel),
                           typeof(scratch), typeof(cache), typeof(moments)}(
                    spec, start_layout, end_layout, kernel, scratch, cache, moments)
            end
        end
        $stg_e(spec::$spec_e, start_layout::AbstractLayout, end_layout::AbstractLayout,
               ::Type{T} = eltype(start_layout), menu::NamedTuple = (;)) where {T} =
            HouseholdStages._build_leaf($stg_e, spec, start_layout, end_layout, T, menu)
        $stg_e(start_layout::AbstractLayout, end_layout::AbstractLayout; kwargs...) =
            $stg_e($spec_e(; kwargs...), start_layout, end_layout)
        $stg_e(layout::AbstractLayout; kwargs...) = $stg_e(layout, layout; kwargs...)
        HouseholdStages.spec_type(::Type{<:$stg_e})  = $spec_e
        HouseholdStages.stage_type(::Type{<:$spec_e}) = $stg_e
        $(esc(:(@doc (@doc $spec_name) $stage_name)))
    end
end

"Build the leaf `S` between two layouts at buffer eltype `T`, carrying `menu`'s moments; the three constructors `@definestage` emits reach it."
function _build_leaf(::Type{S}, spec::AbstractPrimitiveStageSpec, start_layout::AbstractLayout,
                     end_layout::AbstractLayout, ::Type{T}, menu::NamedTuple) where {S<:AbstractStage, T}
    _assert_tangent_seatable(spec, T)
    _assert_precision(spec, T, start_layout)
    kernel  = allocate_kernel(spec, T, start_layout, end_layout)
    scratch = merge(allocate_scratch(spec, T, start_layout, end_layout),
                    (kernel_scratch = kernel_scratch(kernel, start_layout, end_layout, T),))
    cache   = allocate_cache(spec, T, start_layout, end_layout)
    bare    = S(spec, start_layout, end_layout, kernel, scratch, cache, (;))
    reseat!(bare)
    isempty(menu) && return bare
    return S(spec, start_layout, end_layout, kernel, scratch, cache, seed_moments(menu, bare))
end

bundle(spec::AbstractPrimitiveStageSpec, start_layout::AbstractLayout, end_layout::AbstractLayout,
       ::Type{T} = eltype(start_layout)) where {T} =
    stage_type(typeof(spec))(spec, start_layout, end_layout, T)
bundle(spec::AbstractPrimitiveStageSpec, start_layout::AbstractLayout, end_layout::AbstractLayout,
       menu::NamedTuple, ::Type{T} = eltype(start_layout)) where {T} =
    stage_type(typeof(spec))(spec, start_layout, end_layout, T, menu)

"A boundary field of another float precision is refused; a non-float one promotes."
@inline function _assert_boundary_eltype(stage, boundary)
    Sb = primal_eltype(eltype(V_start_buffer(stage)))
    Bd = primal_eltype(eltype(boundary))
    (Sb <: AbstractFloat && Bd <: AbstractFloat && Sb !== Bd) &&
        error("HouseholdStages: a $(eltype(boundary)) field met a $(eltype(V_start_buffer(stage)))-built $(nameof(typeof(stage))); convert the field to $Sb.")
    return nothing
end

"Leaf runner: refill, reseat if anything moved, retain `V_end` for the moments, run the solve op; returns the leaf's own `V_start`."
function backward!(stage::AbstractStage, V_end, env; env_changed = nothing)
    _assert_boundary_eltype(stage, V_end)
    _refill!(fields(stage), env, env_changed) && _reseat_or_unfill!(stage)
    retain_V_end!(stage.moments, V_end)
    op = solve_op(stage, env)
    run_op!(op, inputs(op, stage, V_end)...; dims = _dims(stage.spec, stage.start_layout))
    return stage.scratch.V_start
end

_refill!(fields::Tuple, env, env_changed) =
    mapreduce(f -> refill!(f, env; env_changed), |, fields; init = false)

"Reseat `stage`; a reseat that throws leaves every field unfilled, so no later sweep trusts the fill it refused."
function _reseat_or_unfill!(stage::AbstractStage)
    try
        reseat!(stage)
    catch
        foreach(f -> (f.filled_at = Unfilled()), fields(stage))
        rethrow()
    end
end

_dims(::AbstractPointwiseStageSpec, ::GriddedLayout) = nothing
_dims(spec::AbstractAxisStageSpec, start_layout::GriddedLayout) = Val(axis_position(start_layout, operative_axis(spec)))

"Apply the kernel the last `backward!` seated to `Λ_start`."
function forward!(stage::AbstractStage, Λ_start::AbstractArray)
    _assert_boundary_eltype(stage, Λ_start)
    return forward!(stage.scratch.Λ_end, stage.spec, stage.start_layout, stage.end_layout, Λ_start;
                    kernel=stage.kernel, scratch=stage.scratch)
end

forward!(Λ_end, ::AbstractStageSpec, ::GriddedLayout, ::GriddedLayout, Λ_start; kernel, scratch) =
    (forward!(Λ_end, kernel, Λ_start; scratch = scratch.kernel_scratch); Λ_end)

forward!(stage::AbstractStage, Λ::GriddedPopulation) =
    GriddedPopulation(forward!(stage, masses(Λ)))

# Dependency machinery #
#----------------------#

"The `env` fields the spec type itself reads."
static_env_deps(::Type{<:AbstractStageSpec}) = NamedTuple()

"Names of the `env` fields a stage reads: its static deps, its env-resolved spec fields, its moments' and its components'."
function effective_env_slice(spec::AbstractStageSpec)
    own = (keys(static_env_deps(typeof(spec)))..., _env_field_names(spec)...)
    return Tuple(unique((own..., _flatmap(effective_env_slice, components(spec))...)))
end
effective_env_slice(stage::AbstractStage) =
    Tuple(unique((effective_env_slice(stage.spec)..., _moment_env_keys(stage)...)))

_env_field_names(spec::AbstractStageSpec) =
    _flatmap(env_keys, ntuple(i -> getfield(spec, i), fieldcount(typeof(spec))))

"Check that `env` provides every field in `effective_env_slice(x)`."
function validate_env(x::Union{AbstractStageSpec, AbstractStage}, env)
    needed = effective_env_slice(x)
    missing_keys = Symbol[k for k in needed if !haskey(env, k)]
    isempty(missing_keys) ||
        error("env is missing required fields: $missing_keys; provided: $(keys(env))")
    return nothing
end

"A `NamedTuple` of `nothing`s under every env field `x` reads, the names `make_env` requires."
function env_schema(x::Union{AbstractStageSpec, AbstractStage})
    names = effective_env_slice(x)
    return NamedTuple{names}(ntuple(_ -> nothing, length(names)))
end

"Construct an env NamedTuple from kwargs, validated against `effective_env_slice(x)`."
function make_env(x::Union{AbstractStageSpec, AbstractStage}; kwargs...)
    needed   = effective_env_slice(x)
    provided = keys(kwargs)
    missing_keys = Symbol[k for k in needed if !(k in provided)]
    isempty(missing_keys) ||
        error("make_env: missing required env fields: $missing_keys; provided: $(collect(provided))")
    return NamedTuple(kwargs)
end

# Sequence-space Jacobians #
#==========================#
#
# The fake-news algorithm at the steady state: anticipation sweeps, expectation vectors, assembly.

# Expectation vectors #
#---------------------#

"""
Expectation vectors `ℰ_t = (𝐊ᵀ)^t f` of `integrand`, for `t = 0,…,T-1`. Requires the chain's kernels
already seated by `backward!(chain, V_terminal, env_ss)`.
"""
expectation_vectors(chain::AbstractStage, integrand::Function, T::Int) =
    expectation_vectors(chain, integrand.(cell_array(end_layout(chain))), T)

"The same recursion from a seed `ℰ₀` materialized over the end layout, converted to the chain's eltype."
function expectation_vectors(chain::AbstractStage, E0::AbstractArray, T::Int)
    T ≥ 1 || throw(ArgumentError("expectation_vectors: T must be at least 1"))
    _assert_endomorphism(chain, "expectation_vectors")
    results = [eltype(chain).(E0)]
    for _ in 2:T
        push!(results, copy(forward_adjoint!(chain, results[end])))
    end
    return results
end

# Seed pullback — a moment's integrand, pulled back to the start of the block #
#-----------------------------------------------------------------------------#

"The seed on the emitting leaf: its integrand field at full size, pulled through the leaf's own kernel if end-side."
function _pullback(leaf::AbstractStage, name::Symbol)
    e = leaf.moments[name]
    y = similar(V_start_buffer(leaf), layout_size(e.layout)) .= e.field.data
    return e.moment.side === :start ? y : forward_adjoint!(leaf, y)
end

function _pullback(chain::ChainStage, name::Symbol)
    stages = components(chain)
    k = findfirst(s -> name in moment_names(s), stages)
    E = _pullback(stages[k], name)
    for j in (k - 1):-1:1
        E = forward_adjoint!(stages[j], E)
    end
    return E
end

"Each factor's seed in its own slice, zeros where a factor does not emit `name`."
function _pullback(p::ProductStage, name::Symbol)
    seed(c) = name in moment_names(c) ? _pullback(c, name) :
              fill!(similar(V_start_buffer(c), layout_size(start_layout(c))), 0)
    return cat(map(seed, components(p))...; dims = axis_position(start_layout(p), p.spec.axis))
end

"""The expectation recursion's seed `ℰ_1` for moment `name`: its seated integrand pulled back through
the β-free `forward_adjoint!` of every component before it. Requires the kernels seated by a prior
`backward!` and the integrand by a `compute_moments!`.
"""
function seed_pullback(stage::AbstractStage, name::Symbol)
    name in moment_names(stage) ||
        error("seed_pullback: the block emits no moment named :$name; it emits $(moment_names(stage)).")
    return copy(_pullback(stage, name))
end

"""
Expectation vectors `[ℰ_1, …, ℰ_{T-1}]` of the moment `name` over a `T`-period horizon, from the seed
`ℰ_1 = seed_pullback(stage, name)` — the rows `t ≥ 1` of the fake-news matrix, in order; empty at
`T = 1`. Requires the block's kernels seated by a prior `backward!(stage, V_terminal, env_ss)` and
the integrand seated by a `compute_moments!`.
"""
function expectation_vectors(stage::AbstractStage, name::Symbol, T::Int)
    ℰ_1 = seed_pullback(stage, name)
    T == 1 && return typeof(ℰ_1)[]
    return expectation_vectors(stage, ℰ_1, T - 1)
end

# Assembly #
#----------#

"Cumulate the fake-news matrix `F` into a sequence-space Jacobian along anti-diagonals."
function J_from_F(F::AbstractMatrix)
    T_lookahead, T = size(F)
    J = copy(F)
    for t in 2:T, s in 1:(T_lookahead - 1)
        J[s + 1, t] += J[s, t - 1]
    end
    return J
end

"Assemble the fake-news matrix: row 1 is `curlyY`, row `s+1` pairs the `s`-ahead `curlyE[s]` with each `curlyD[t]`, in one product."
function build_F(curlyY::AbstractVector, curlyD::AbstractVector, curlyE::AbstractVector)
    length(curlyD) == length(curlyY) || throw(DimensionMismatch("curlyD must have the same length as curlyY (one per shock time)"))
    isempty(curlyE) && return permutedims(curlyY)
    news = Array(_as_columns(curlyE)' * _as_columns(curlyD))
    return vcat(permutedims(curlyY), news)
end

_as_columns(arrays::AbstractVector) = reduce(hcat, vec.(arrays))


# The finite-difference step #
#----------------------------#

"""The step every `:fd` derivative service defaults to, a table over the block's precision: `1e-5` at
`Float64` and `1e-4` at `Float32`, each the step of smallest worst-case error against the `:dual`
reference on an Aiyagari chain; any other precision gets the classical `eps(P)^(1/3)`, unmeasured.
"""
_default_fd_step(stage::AbstractStage) = _default_fd_step(primal_eltype(eltype(stage)))
_default_fd_step(::Type{Float64}) = 1e-5                                    # measured
_default_fd_step(::Type{Float32}) = 1.0f-4                                  # measured
_default_fd_step(::Type{P}) where {P <: AbstractFloat} = P(eps(P)^(1/3))    # classical, unmeasured

"""`h` at the block's precision `P`, or at its own wider type under `allow_wide_step`; a step `P` cannot
represent is refused, since dividing a `P` difference by it would widen every
inner product after it.
"""
function _step_at_precision(who::AbstractString, stage::AbstractStage, h::Real, allow_wide_step::Bool)
    P = primal_eltype(eltype(stage))
    promote_type(typeof(h), P) === P && return P(h)
    allow_wide_step || throw(ArgumentError(
        "$who: the block's precision is $P and h::$(typeof(h)) is wider than it, so the difference " *
        "quotient and every inner product after it would run at $(promote_type(typeof(h), P)); pass " *
        "a $P step such as $(repr(P(h))), or `allow_wide_step = true` to differentiate at the wider one."))
    return h
end


# The driver #
#------------#

const DEFAULT_N_DUAL = 8

"""Sequence-space Jacobians of the block's moments in its `env` inputs: `J[t, s] = ∂y_t/∂env_s` over a
`T`-period horizon, rows output dates and columns shock dates (index 1 is date 0 on both). `inputs`
names the env fields to differentiate and `outputs` the moments, each defaulting to every one the
block declares; the default does not filter, so a block declaring an array-valued (`by`) moment is
refused by name until `outputs` names the scalar ones. `mode` is `:fd`, two primal lanes at
`env_ss ± h`, or `:dual`, one Dual sweep per `n_dual` inputs, which reads no step at all and so
ignores a wide `h` rather than refusing it. The steady state at `env_ss` is solved here unless the
buffers already hold it, and is left in them. Returns a `Dict` keyed by `(input, output)` at the
block's precision, bare for a single pair.
"""
function compute_fake_news_ssj(stage::AbstractStage, env_ss, T::Int;
                               inputs=nothing, outputs=nothing, mode::Symbol=:fd, h::Real=_default_fd_step(stage),
                               allow_wide_step::Bool=false, n_dual::Int=DEFAULT_N_DUAL)
    Fs = _fake_news_matrices("compute_fake_news_ssj", stage, env_ss, T; inputs, outputs, mode, h, allow_wide_step, n_dual)
    return _wrap_result(_at_precision(stage, Dict(pair => J_from_F(F) for (pair, F) in Fs)))
end

"""The fake-news matrices behind `compute_fake_news_ssj`, before cumulation: `F[t, s]` is the date-`t`
response to news at date 0 of a shock at date `s`, so the `k`-th diagonal's sum is the `k`-th Laurent
coefficient of the block's symbol. Same keywords and keying as that driver, at the eltype the
assembly ran at.
"""
compute_fake_news_matrix(stage::AbstractStage, env_ss, T::Int;
                         inputs=nothing, outputs=nothing, mode::Symbol=:fd, h::Real=_default_fd_step(stage),
                         allow_wide_step::Bool=false, n_dual::Int=DEFAULT_N_DUAL) =
    _wrap_result(_fake_news_matrices("compute_fake_news_matrix", stage, env_ss, T; inputs, outputs, mode, h, allow_wide_step, n_dual))

_wrap_result(by_pair::Dict) = length(by_pair) == 1 ? only(values(by_pair)) : by_pair

_at_precision(stage::AbstractStage, by_pair::AbstractDict) =
    Dict(pair => convert(Matrix{primal_eltype(eltype(stage))}, M) for (pair, M) in by_pair)

"The fake-news matrices of every requested pair; the step is resolved before the base point is solved, and `:dual` reads none."
function _fake_news_matrices(who::AbstractString, stage::AbstractStage, env_ss, T::Int;
                             inputs, outputs, mode::Symbol, h::Real, allow_wide_step::Bool, n_dual::Int)
    step = mode === :fd ? _step_at_precision(who, stage, h, allow_wide_step) : h
    (; V_ss, Λ_ss, in_names, out_names) =
        _derivative_service_setup(who, stage, env_ss, inputs, outputs, mode)

    curlyE = Dict(o => expectation_vectors(stage, o, T) for o in out_names)   # [ℰ_1, …, ℰ_{T-1}]

    Fs = Dict{Tuple{Symbol, Symbol}, Matrix{mode === :fd ? promote_type(eltype(V_ss), typeof(step)) : eltype(V_ss)}}()
    for chunk in Iterators.partition(in_names, mode === :dual ? n_dual : 1)
        YDs = _fake_news_YD(stage, env_ss, V_ss, Λ_ss, T, Tuple(chunk), Val(mode); h=step, out_names)
        for (input, (; curlyD, curlyY)) in zip(chunk, YDs), output in out_names
            Fs[(input, output)] = build_F(curlyY[output], curlyD, curlyE[output])
        end
    end
    # Leave the buffers at the steady state.
    copyto!(V_start_buffer(stage), V_ss)
    copyto!(Λ_end_buffer(stage),   Λ_ss)
    return Fs
end

"Check the preconditions, seat the steady state of `env_ss`, and resolve the input and output names."
function _derivative_service_setup(who::AbstractString, stage::AbstractStage, env_ss,
                                   inputs, outputs, mode::Symbol)
    out_names = _output_names(who, stage, outputs)
    mode in (:fd, :dual) || throw(ArgumentError("$who: mode = :$mode; the implemented modes are :fd and :dual."))
    _assert_endomorphism(stage, who)
    _check_tangent_grade(who, stage.spec, mode)

    in_names = inputs === nothing ? Tuple(effective_env_slice(stage)) : Tuple(inputs)
    isempty(in_names) &&
        error("$who: the block declares no env fields (it reads `env` only through closures, which are not introspected); name the fields to differentiate, as in `inputs = (:r,)`.")
    base = _seat_base_point!(stage, env_ss)
    compute_moments!(stage, base.Λ_ss, env_ss)   # the seeds the fake-news pullback reads
    return (; base..., in_names, out_names)
end

"The moments a derivative service differentiates, every one the block emits or those in `outputs`, each checked to exist and to be a scalar."
function _output_names(who::AbstractString, stage::AbstractStage, outputs)
    names = moment_names(stage)
    !isempty(names) || throw(ArgumentError("$who: the block emits no moments; attach some with `with_moments(stage; …)` first."))
    out_names = outputs === nothing ? names : Tuple(outputs)
    unknown   = filter(o -> !(o in names), out_names)
    isempty(unknown) || error("$who: outputs $unknown are not moments this block emits; it emits $names.")
    m      = moments(stage)
    arrays = filter(o -> !(m[o] isa Number), out_names)
    isempty(arrays) || error("$who: outputs $arrays are array-valued (a `by` moment); the derivative services take scalar outputs only — name scalar moments in `outputs`.")
    return out_names
end

"The tolerance the derivative services solve their own steady state to."
const SS_PRECONDITION_TOL = 1e-11

"""Seat the steady state of `env_ss` in the block's buffers, unless they already hold one, and return
it as `(; V_ss, Λ_ss)`.
"""
function _seat_base_point!(stage::AbstractStage, env_ss)
    V, Λ = copy(V_start_buffer(stage)), copy(Λ_end_buffer(stage))
    !all(iszero, Λ) && _is_steady_state(stage, env_ss, V, Λ) && return (; V_ss = V, Λ_ss = Λ)
    res = solve_steady_state_given_env!(stage, env_ss; vfi_tol = SS_PRECONDITION_TOL, lambda_tol = SS_PRECONDITION_TOL,
                                        Λ_init = all(iszero, Λ) ? nothing : Λ)
    return (; V_ss = res.V, Λ_ss = res.Λ)
end

"Whether one `backward!` moves `V` and one `forward!` moves `Λ` by less than their bars; the buffers are left as they were."
function _is_steady_state(stage::AbstractStage, env_ss, V, Λ)
    residual_V = _sup_norm_diff(backward!(stage, V, env_ss), V)
    copyto!(V_start_buffer(stage), V)
    residual_Λ = _sup_norm_diff(forward!(stage, Λ), Λ)
    copyto!(Λ_end_buffer(stage), Λ)
    return residual_V ≤ 1e-6 * (1 + _finite_sup_norm(V)) && residual_Λ ≤ 1e-10
end

"A `:wrong_object` component: `:fd` warns and runs, `:dual` refuses."
function _check_tangent_grade(who::AbstractString, spec::AbstractStageSpec, mode::Symbol)
    hard = _wrong_object_names(spec)
    isempty(hard) && return nothing
    mode === :dual && error("$who: $hard is `:wrong_object` (see `tangent_grade`): a hard argmax has no tangent to seat, so no Dual chain over it exists; use `mode = :fd`, or a `LogitChoiceStage` or `ContinuousArgmaxStage`, which carry tangents.")
    @warn "$who: $hard is `:wrong_object` (see `tangent_grade`); this Jacobian is h-fragile within `h` of a switch."
    return nothing
end

function _wrong_object_names(spec::AbstractStageSpec)
    isempty(components(spec)) || return _flatmap(_wrong_object_names, components(spec))
    return tangent_grade(spec) === :wrong_object ? (nameof(typeof(spec)),) : ()
end

"One period of `chain` at `env`: `V` pulled back and `Λ` pushed forward, each as a copy, and the moments paired."
function _period!(chain::AbstractStage, V, Λ, env; env_changed::Bool)
    V̂, Λ̂ = copy(backward!(chain, V, env; env_changed)), copy(forward!(chain, Λ))
    compute_moments!(chain, Λ, env; env_changed)
    return V̂, Λ̂, moments(chain)
end

"The anticipation loop: the block swept at `env₀`, then at `env_ss` for `T − 1` more distances; the chain-end images, the moments each sweep paired, and the last `V`."
function _anticipation_sweep!(chain::AbstractStage, env₀, env_ss, V₀, Λ_ss, T::Int)
    imgs, moms, V = Vector{typeof(Λ_ss)}(undef, T), Vector{typeof(moments(chain))}(undef, T), V₀
    for u in 0:(T - 1)                                  # env moves at u = 0 and u = 1 only
        V, imgs[u + 1], moms[u + 1] = _period!(chain, V, Λ_ss, u == 0 ? env₀ : env_ss; env_changed = u <= 1)
    end
    return (imgs, moms, V)
end

_fd_lane(stage::AbstractStage, env_ss, V_ss, Λ_ss, T::Int, input::Symbol, δ::Real) =
    _anticipation_sweep!(with_eltype(stage, primal_eltype(eltype(stage))), _perturb(env_ss, input, δ),
                         env_ss, V_ss, Λ_ss, T)

"`mode = :fd`: two primal sweeps at `env_ss ± h`, differenced into `𝒟_u` and `𝒴_u` at the block's precision."
_fake_news_YD(stage::AbstractStage, env_ss, V_ss, Λ_ss, T::Int, inputs::Tuple, ::Val{:fd};
              h::Real, out_names) =
    map(inputs) do input
        (imgs_p, moms_p) = _fd_lane(stage, env_ss, V_ss, Λ_ss, T, input, +h)
        (imgs_m, moms_m) = _fd_lane(stage, env_ss, V_ss, Λ_ss, T, input, -h)
        (; curlyD = [(imgs_p[u] .- imgs_m[u]) ./ 2h for u in 1:T],
           curlyY = Dict(o => [(moms_p[u][o] - moms_m[u][o]) / 2h for u in 1:T] for o in out_names))
    end

struct FakeNewsProbe end
const FakeNewsTag = typeof(ForwardDiff.Tag(FakeNewsProbe(), Float64))

"`mode = :dual`: one Dual chain swept once, `𝒟_u` and `𝒴_u` read off its partials; `h` goes unread."
function _fake_news_YD(stage::AbstractStage, env_ss, V_ss, Λ_ss, T::Int, inputs::Tuple, ::Val{:dual};
                       h::Real, out_names)
    TD = ForwardDiff.Dual{FakeNewsTag, primal_eltype(eltype(stage)), length(inputs)}
    (imgs, moms, _) = _anticipation_sweep!(with_eltype(stage, TD), _seed_env(env_ss, inputs, TD), env_ss,
                                           TD.(V_ss), TD.(Λ_ss), T)
    return map(eachindex(inputs)) do k
        (; curlyD = [ForwardDiff.partials.(img, k) for img in imgs],
           curlyY = Dict(o => [ForwardDiff.partials(m[o], k) for m in moms] for o in out_names))
    end
end

"`env` lifted to the Dual eltype `TD`, with a unit partial in direction `k` on `inputs[k]`."
function _seed_env(env, inputs::Tuple, ::Type{TD}) where {TD}
    N    = length(inputs)
    P    = ForwardDiff.valtype(TD)
    seed = ntuple(k -> TD(P(env[inputs[k]]), ForwardDiff.Partials(ntuple(j -> P(j == k), N))), N)
    return merge(env, NamedTuple{inputs}(seed))
end

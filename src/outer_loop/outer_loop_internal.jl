# Outer-loop internals #
#======================#
#
# The Λ the forward solver starts from, the shared fixed-point loop and the guards it runs under,
# the deterministic transition path, and the steady-state gradient engine.

# The forward solver's default start #
#------------------------------------#

"""
The uniform distribution over a stage's start layout, allocated like the stage's own `V_start` so a
device-resident stage gets a device-resident `Λ`.
"""
function _default_Λ_init(stage::AbstractStage)
    dims = layout_size(start_layout(stage))
    return fill!(similar(V_start_buffer(stage), dims), inv(prod(dims)))
end


# The fixed-point loop and its guards #
#-------------------------------------#

"Refuse a stage whose two layouts are not equal, by layout rather than size."
_assert_endomorphism(start_lay::AbstractLayout, end_lay::AbstractLayout, who::AbstractString) =
    start_lay == end_lay || throw(ArgumentError("$who: a fixed point's two ends must be the same layout; this one runs $(layout_size(start_lay)) → $(layout_size(end_lay)).$(_layout_mismatch_hint(start_lay, end_lay))"))

_assert_endomorphism(stage::AbstractStage, who::AbstractString) =
    _assert_endomorphism(start_layout(stage), end_layout(stage), who)

_finite_sup_norm(x) = mapreduce(v -> isfinite(v) ? abs(v) : zero(v), max, x; init = zero(eltype(x)))

_sup_norm_diff(new, old) = _finite_sup_norm(new .- old)

"A `Dual` iterate is refused: the derivative of a fixed point is not the derivative of the loop that finds it."
_assert_no_tangents(::Type{T}, who::AbstractString) where {T} =
    typeintersect(T, ForwardDiff.Dual) === Union{} || throw(ArgumentError("$who: a Dual-eltype iterate is refused; use `compute_steady_state_gradient(mode = :fd)`."))

"Iterate `step!` from `x0` until the sup-norm step is within `tol`, refusing at `maxiter`; `x` is the loop's own copy."
function _iterate_to_fixpoint(step!, x0; tol::Real, maxiter::Int, who::AbstractString)
    _assert_no_tangents(eltype(x0), who)
    x, diff, iters = copy(x0), Inf, 0
    while diff > tol
        x_new = step!(x, iters)
        diff  = _sup_norm_diff(x_new, x)
        x    .= x_new
        iters += 1
        iters == maxiter && error("$who: failed to converge in $maxiter iterations (last diff = $diff)")
    end
    return (; x, iters, converged=true)
end

"The fixed point of `step!` from `x0` on an endomorphic `stage`, written back into `buffer`."
function _solve_fixpoint!(step!, stage::AbstractStage, buffer, x0; tol::Real, maxiter::Int, who::AbstractString)
    _assert_endomorphism(stage, who)
    res = _iterate_to_fixpoint(step!, x0; tol, maxiter, who)
    copyto!(buffer, res.x)
    return res
end


# Transition path #
#-----------------#

"""The blocks seated along the path, one rebuilt per period at the eltype of `V_T` unless `hh_path`
repeats one, and `V_path[t]`, the value at the start of period `t`.
"""
function _seat_path!(stage::AbstractStage, env_path::AbstractVector, V_T::AbstractArray;
                     hh_path = [with_eltype(stage, eltype(V_T)) for _ in env_path])
    T_steps = length(env_path)
    Tel     = eltype(V_T)

    dims_V = size(V_T)
    V_path = [similar(V_start_buffer(stage), Tel, dims_V) for _ in 1:T_steps+1]
    copyto!(V_path[T_steps+1], V_T)

    for t in T_steps:-1:1
        V_t = backward!(hh_path[t], V_path[t+1], env_path[t])
        copyto!(V_path[t], V_t)
    end
    return (; hh_path, V_path)
end

"""
Deterministic transition along `env_path` on one block at the eltype of `V_T`, re-solved at each period
before it pushes the measure; `moments_path[t]` is period `t`'s block evaluated against that measure.
"""
function solve_transition_given_env_path!(stage::AbstractStage, env_path::AbstractVector;
                                          Λ_0::AbstractArray, V_T::AbstractArray)
    T_steps = length(env_path)
    T_steps >= 1 || throw(ArgumentError("solve_transition_given_env_path!: the path must have at least one period."))
    _assert_endomorphism(stage, "solve_transition_given_env_path!")

    Tel        = eltype(V_T)
    hh         = with_eltype(stage, Tel)
    (; V_path) = _seat_path!(stage, env_path, V_T; hh_path = fill(hh, T_steps))

    Λ_path = [similar(V_start_buffer(stage), Tel, size(Λ_0)) for _ in 1:T_steps+1]
    copyto!(Λ_path[1], Λ_0)
    moments_path = map(1:T_steps) do t
        backward!(hh, V_path[t+1], env_path[t])
        copyto!(Λ_path[t+1], forward!(hh, Λ_path[t]))
        compute_moments!(hh, Λ_path[t], env_path[t])
        moments(hh)
    end
    return (; V_path, Λ_path, moments_path)
end


# Steady-state gradient engine #
#------------------------------#

function _perturb(env, name::Symbol, amount::Real)
    haskey(env, name) || throw(ArgumentError("the derivative services: `env` has no field `$name` to perturb; it holds $(keys(env))."))
    return merge(env, NamedTuple{(name,)}((getproperty(env, name) + amount,)))
end

function _moments_at(stage::AbstractStage, env, V_init, Λ_init; kwargs...)
    solve_steady_state_given_env!(stage, env; V_init=copy(V_init), Λ_init=copy(Λ_init), kwargs...)
    return moments(stage)
end

"Central differences of the steady state re-solved at `env_ss ± h·e_input`."
function _ss_gradient_fd(stage::AbstractStage, env_ss, V_ss, Λ_ss, inputs::Tuple, out_names;
                         h::Real, kwargs...)
    primal = with_eltype(stage, primal_eltype(eltype(stage)))
    lane(input, δ) = _moments_at(primal, _perturb(env_ss, input, δ), V_ss, Λ_ss; kwargs...)
    ∂m = Dict{Tuple{Symbol, Symbol}, primal_eltype(eltype(stage))}()
    for input in inputs
        m_up, m_dn = lane(input, +h), lane(input, -h)
        for o in out_names
            ∂m[(input, o)] = (m_up[o] - m_dn[o]) / 2h
        end
    end
    return ∂m
end


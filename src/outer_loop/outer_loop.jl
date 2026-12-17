# Outer-loop public API #
#=======================#
#
# Single-env solves warm-starting from the stage's buffers, the derivative services, and the
# transition delegate. Every entry point reaches its stage through the accessors and sweeps every
# stage answers, and evaluates its moments once its sweeps have converged.

# Inner fixed points #
#--------------------#

"Backward-iterate `V` to its fixed point at a fixed `env`, warm-starting from the stage's `V_start` buffer unless `V_init` is given, and write `V` back."
function solve_vfi_steady_state_given_env!(stage::AbstractStage, env; V_init = nothing, tol::Real = 1e-7, maxiter::Int = 4000)
    res = _solve_fixpoint!(stage, V_start_buffer(stage), @something(V_init, copy(V_start_buffer(stage)));
                           tol, maxiter, who = "solve_vfi_steady_state_given_env!") do V, iters
        backward!(stage, V, env; env_changed = iters == 0 ? nothing : false)
    end
    return (; V = res.x, res.iters, res.converged)
end

"Forward-iterate `Λ` from `Λ_init` or the uniform default to the stationary distribution, through the kernels the last `backward!` seated, and write `Λ` back."
function solve_lambda_steady_state_given_env!(stage::AbstractStage; Λ_init = nothing, tol::Real = 1e-6, maxiter::Int = 20_000)
    res = _solve_fixpoint!((Λ, _) -> forward!(stage, Λ), stage, Λ_end_buffer(stage), @something(Λ_init, _default_Λ_init(stage));
                           tol, maxiter, who = "solve_lambda_steady_state_given_env!")
    return (; Λ = res.x, res.iters, res.converged)
end


# Bundle: V then Λ at a single env #
#----------------------------------#

"""
Solve the household block at one `env`: `V`, then the stationary `Λ`, then the moments the block
emits. One last `forward!` carries the converged iterate across the block, so every moment pairs
with the measure reaching its own boundary on that one sweep.
"""
function solve_steady_state_given_env!(stage::AbstractStage, env;
                                       vfi_tol::Real       = 1e-7,
                                       vfi_maxiter::Int    = 4000,
                                       lambda_tol::Real    = 1e-6,
                                       lambda_maxiter::Int = 20_000,
                                       V_init              = nothing,
                                       Λ_init              = nothing)
    vfi = solve_vfi_steady_state_given_env!(stage, env; V_init, tol=vfi_tol, maxiter=vfi_maxiter)
    lam = solve_lambda_steady_state_given_env!(stage; Λ_init, tol=lambda_tol, maxiter=lambda_maxiter)
    Λ   = copy(forward!(stage, lam.Λ))          # one sweep of the converged iterate across the block
    compute_moments!(stage, lam.Λ, env)
    tabulated = integrands(stage)
    return (; vfi.V, Λ,
            moments = moments(stage), integrands = tabulated, policies = tabulated,
            history = (vfi_iters = vfi.iters, lambda_iters = lam.iters),
            iters   = vfi.iters + lam.iters)
end


# Steady-state gradient, and the transition delegate #
#----------------------------------------------------#

"""
The permanent-shock comparative static `∂(steady-state moment)/∂env`, a `Dict` keyed by
`(input, output)` at the block's precision, by `:fd` alone: `h` defaults to `_default_fd_step` and a
wider one is refused unless `allow_wide_step`, which widens the difference quotient alone.
"""
function compute_steady_state_gradient(stage::AbstractStage, env_ss;
                                       inputs=nothing, outputs=nothing, mode::Symbol=:fd,
                                       h::Real=_default_fd_step(stage), allow_wide_step::Bool=false, kwargs...)
    mode === :fd || throw(ArgumentError("compute_steady_state_gradient: differentiating a fixed point is out of scope; `:fd` re-solves at `env ± h`."))
    step = _step_at_precision("compute_steady_state_gradient", stage, h, allow_wide_step)
    (; V_ss, Λ_ss, in_names, out_names) =
        _derivative_service_setup("compute_steady_state_gradient", stage, env_ss, inputs, outputs, mode)
    tols = merge((; vfi_tol = SS_PRECONDITION_TOL, lambda_tol = SS_PRECONDITION_TOL), values(kwargs))
    return _ss_gradient_fd(stage, env_ss, V_ss, Λ_ss, in_names, out_names; h=step, tols...)
end


"""
The direct method: one Dual replay of `env_path` gives `∂(moment path)/∂env_path[s][input]`, column
`s` of the Jacobian, as a NamedTuple of vectors over output dates.
"""
function compute_direct_ssj(stage::AbstractStage, env_path::AbstractVector;
                            input::Symbol, s::Int, Λ_0::AbstractArray, V_T::AbstractArray, outputs=nothing)
    names = _output_names("compute_direct_ssj", stage, outputs)
    1 ≤ s ≤ length(env_path) || throw(ArgumentError("compute_direct_ssj: shock date s = $s is outside the 1:$(length(env_path)) path."))
    TD   = ForwardDiff.Dual{HhsLiftTag, primal_eltype(eltype(stage)), 1}
    path = [t == s ? _seed_env(env_path[t], (input,), TD) : env_path[t] for t in eachindex(env_path)]
    res  = solve_transition_given_env_path!(stage, path; Λ_0, V_T=TD.(V_T))
    return NamedTuple{names}(map(o -> [ForwardDiff.partials(m[o], 1) for m in res.moments_path], names))
end

# Envelope-class fake-news driver #
#=================================#
#
# Sequence-space Jacobians for a block with one scalar discount: the tangent sweeps, the
# marginal-utility and expectation sequences, their demeaning and Krylov compression, and the
# fake-news matrix cumulated into `J`; `SSJ_DERIVATIVES.md` states the algorithm, and the `:dual`
# lane of `compute_fake_news_ssj` beside this file is the convention where it is silent.

using LinearAlgebra: norm
using Random: MersenneTwister

struct EnvelopeProbe end
const EnvelopeTag = typeof(ForwardDiff.Tag(EnvelopeProbe(), Float64))

"The driver's base tolerance by the block's precision: `1e-8` at `Float64`, `1e-4` at `Float32`, `sqrt(eps(P))` elsewhere; `envelope_tol` defaults to `100` times it."
_default_tol(::Type{Float64}) = 1e-8
_default_tol(::Type{Float32}) = 1.0f-4
_default_tol(::Type{P}) where {P <: AbstractFloat} = sqrt(eps(P))

"The number of consecutive sequence columns that must sit below `tol` and decrease before generation stops."
const _HYSTERESIS = 4

# The discount read off the spec tree #
#-------------------------------------#

_scale_leaves(spec::AbstractStageSpec) =
    isempty(components(spec)) ? (spec isa PointwiseScaleSpec ? (spec,) : ()) :
    _flatmap(_scale_leaves, components(spec))

_sides_agree(a, f) = (a isa Real && f isa Real && a == f) || (a isa FromEnv && f isa FromEnv && a == f)

"""`β`, the product at the block's precision of the discount leaves' `backward` values: a leaf is a
discount when its `forward` is the `Real` one and its `backward` a `Real` other than one; a leaf whose
sides agree is envelope-adjoint and contributes nothing; any other leaf, or no discount, is refused.
"""
function _scalar_discount(stage::AbstractStage)
    P     = primal_eltype(eltype(stage))
    β     = one(P)
    found = false
    for leaf in _scale_leaves(stage.spec)
        a, f = leaf.backward, leaf.forward
        if f isa Real && f == 1 && a isa Real && a != 1
            β = β * P(a); found = true
        elseif !_sides_agree(a, f)
            error("the envelope driver needs scalar discounts and envelope-adjoint scales; $(nameof(typeof(leaf))) has backward $a and forward $f")
        end
    end
    found || error("the envelope driver needs scalar discounts and envelope-adjoint scales; $(nameof(typeof(stage))) has no discount leaf")
    return β
end

# The device boundary #
#---------------------#

"`x` on the device `stage` lives on, as it stands when already there."
_on_device(stage::AbstractStage, x::AbstractArray) = adapt(_stage_device(stage), x)

"`x` on the host, as it stands when already there; the driver's own algebra runs here."
_on_host(x::AbstractArray) = adapt(Array, x)

"`forward_adjoint!` of the host direction `w` shaped as `like`, read back as a host vector."
_adjoint_host(stage::AbstractStage, w::AbstractVector, like) =
    vec(_on_host(forward_adjoint!(stage, _on_device(stage, reshape(w, axes(like))))))

"The `Dual` array over `V` whose partials are the arrays `dirs`, one broadcast, so it builds on `V`'s device."
_seeded(::Type{Dual{T, P, N}}, V::AbstractArray, dirs::Tuple) where {T, P, N} =
    broadcast((v, d...) -> Dual{T, P, N}(P(v), ForwardDiff.Partials{N, P}(P.(d))), V, dirs...)

# The sweeps #
#------------#

"One input's X-seeded read: the start-of-period value partial `u_X`, the end-of-period distribution partial `Ψ`, and each output's partial."
struct XSeeded{P}
    u_X  :: Vector{P}
    Ψ    :: Vector{P}
    ∂y∂X :: Dict{Symbol, P}
end

"The X-seeded sweep for one batch of inputs: the `:dual` lane's step `u = 0` at the seeded `env`, one `XSeeded` per input."
function _x_seeded_sweep!(chain::AbstractStage, env_ss, V_ss, Λ_ss, out_names::Tuple, chunk::Tuple)
    TD = eltype(V_start_buffer(chain))
    (imgs, moms, V) = _anticipation_sweep!(chain, _seed_env(env_ss, chunk, TD), env_ss, TD.(V_ss), TD.(Λ_ss), 1)
    return map(eachindex(chunk)) do k
        XSeeded(vec(_on_host(ForwardDiff.partials.(V, k))), vec(_on_host(ForwardDiff.partials.(only(imgs), k))),
                Dict(o => ForwardDiff.partials(moms[1][o], k) for o in out_names))
    end
end

"The X-seeded reads of every input, `n_dual` inputs per Dual sweep."
function _x_seeded(stage::AbstractStage, env_ss, V_ss, Λ_ss, in_names, out_names, n_dual::Int, ::Type{P}) where {P}
    X = Dict{Symbol, XSeeded{P}}()
    for chunk in Iterators.partition(in_names, n_dual)
        chain_X = with_eltype(stage, Dual{EnvelopeTag, P, length(chunk)})
        for (input, x) in zip(chunk, _x_seeded_sweep!(chain_X, env_ss, V_ss, Λ_ss, out_names, Tuple(chunk)))
            X[input] = x
        end
    end
    return X
end

"""The V-seeded sweeps over the direction vectors `cols`, `n_dual` at a time with zero padding, the
first batch seating the kernels unless `seated`: the value tangents `𝐁ᵀw`, `G = Φw` and each output's
partial, by column.
"""
function _v_seeded_columns(vchain, env_ss, V_ss, Λ_ss, out_names, cols, n::Int, n_dual::Int, ::Type{P};
                           seated::Bool) where {P}
    TD, k    = eltype(V_start_buffer(vchain)), length(cols)
    value, G = Matrix{P}(undef, n, k), Matrix{P}(undef, n, k)
    Ẏ        = Dict(o => Vector{P}(undef, k) for o in out_names)
    for (s, batch) in enumerate(Iterators.partition(1:k, n_dual))
        dirs = ntuple(b -> b ≤ length(batch) ? _on_device(vchain, reshape(cols[batch[b]], axes(V_ss))) : zero(V_ss), n_dual)
        V̂, Λ̂, moms = _period!(vchain, _seeded(TD, V_ss, dirs), TD.(Λ_ss), env_ss; env_changed = !(seated || s > 1))
        for (b, j) in enumerate(batch)
            value[:, j], G[:, j] = _on_host(ForwardDiff.partials.(vec(V̂), b)), _on_host(ForwardDiff.partials.(vec(Λ̂), b))
            foreach(o -> (Ẏ[o][j] = ForwardDiff.partials(moms[o], b)), out_names)
        end
    end
    return (; value, G, Ẏ)
end

"""The envelope identity on one seeded `MersenneTwister(0)` direction, before any work: the relative
residual `‖𝐁ᵀw − β·forward_adjoint!(w)‖∞/‖w‖∞`, refused above `envelope_tol` under the `:envelope`
generator and reported under `:tangent`.
"""
function _identity_check(who, stage::AbstractStage, vchain, β, env_ss, V_ss, Λ_ss, out_names,
                         n::Int, n_dual::Int, generator::Symbol, envelope_tol, ::Type{P}) where {P}
    w = randn(MersenneTwister(0), P, n)
    (; value) = _v_seeded_columns(vchain, env_ss, V_ss, Λ_ss, out_names, [w], n, n_dual, P; seated = false)
    residual = maximum(abs, @view(value[:, 1]) .- β .* _adjoint_host(stage, w, Λ_ss)) /
               maximum(abs, w)
    generator === :envelope && residual > envelope_tol && error("$who: the envelope identity fails on a seeded direction at relative residual $residual; the block is not in the envelope class at this tolerance.")
    return residual
end

# Demeaning and the sequences #
#-----------------------------#

"Whether the block's period kernel is stochastic, `forward_adjoint!(stage, 𝟙) = 𝟙` to `10·eps(P)·n`, which decides demeaning once per run."
function _stochastic_kernel(stage::AbstractStage, Λ_ss, n::Int)
    P  = primal_eltype(eltype(stage))
    return maximum(abs, forward_adjoint!(stage, fill!(similar(Λ_ss, P), one(P))) .- one(P)) ≤ 10 * eps(P) * n
end

"The stop rule for one sequence over `norms` so far: the last `_HYSTERESIS` norms below `tol·norm0` and decreasing."
function _below_tol(norms::AbstractVector, norm0::Real, tol::Real)
    length(norms) ≥ _HYSTERESIS || return false
    tail = norms[end - _HYSTERESIS + 1:end]
    return all(x -> x < tol * norm0, tail) && all(a > b for (a, b) in zip(tail[1:end-1], tail[2:end]))
end

"Every output's expectation sequence `[ℰ_1, …, ℰ_{T−1}]` as `n×(T−1)` columns, demeaned when the kernel is stochastic, their column norms, and the common truncation length `t_star`."
struct Expectations{P}
    E0     :: Dict{Symbol, Matrix{P}}
    norms  :: Dict{Symbol, Vector{P}}
    t_star :: Int
end

function _expectations(stage::AbstractStage, out_names, T::Int, n::Int, Λf, demeaned::Bool,
                       truncate::Bool, tol, ::Type{P}) where {P}
    E0 = Dict{Symbol, Matrix{P}}()
    for o in out_names
        E = _columns(expectation_vectors(stage, o, T), P, n)
        E0[o] = demeaned && T > 1 ? E .- transpose(E[:, 1]) * Λf : E
    end
    norms = Dict(o => [maximum(abs, @view(E0[o][:, j])) for j in 1:(T - 1)] for o in out_names)
    stop  = truncate && demeaned ?
        findfirst(c -> all(o -> _below_tol(@view(norms[o][1:c]), norms[o][1], tol), out_names), _HYSTERESIS:(T - 1)) : nothing
    return Expectations(E0, norms, stop === nothing ? T - 1 : stop + _HYSTERESIS - 1)
end

"""The marginal-utility advance the generator names: `:envelope`, the closed form
`Ẽ_{k+1} = β · forward_adjoint!(Ẽ_k)`; `:tangent`, the chain's own value tangent by one chunk-1
V-seeded sweep, the chain seated by the first.
"""
function _advance(generator::Symbol, stage::AbstractStage, env_ss, V_ss, Λ_ss, out_names, β, n::Int, ::Type{P}) where {P}
    generator === :envelope &&
        return (Ẽ, first) -> β .* _adjoint_host(stage, Ẽ, V_ss)
    tchain = with_eltype(stage, Dual{EnvelopeTag, P, 1})
    return (Ẽ, first) -> _v_seeded_columns(tchain, env_ss, V_ss, Λ_ss, out_names, [Ẽ], n, 1, P; seated = !first).value[:, 1]
end

"One input's compression state: the orthonormal basis `Q`, the coefficient columns stored until `Q` is final, and the largest dropped residual."
mutable struct _CompressionState{P}
    Q       :: Matrix{P}
    C       :: Vector{Vector{P}}
    dropped :: P
end

"""Compress one generated column by modified Gram–Schmidt with one reorthogonalisation — `c = Qᵀv`,
`r = v − Qc`, then `c += Qᵀr`, `r −= Q(Qᵀr)` — appending `r/‖r‖` and recording `‖r‖` in `c` when the
residual clears `drop`, else counting it as dropped; the norm is Euclidean, as `Q`'s unit columns
require. Returns the column to store in `C`.
"""
function _compress!(st::_CompressionState{P}, v::AbstractVector, drop::Real) where {P}
    c  = st.Q' * v
    r  = v .- st.Q * c
    dc = st.Q' * r
    c .+= dc
    r .-= st.Q * dc
    nr = norm(r)
    if nr > drop
        st.Q = hcat(st.Q, r / nr)
        push!(c, nr)
    else
        st.dropped = max(st.dropped, nr)
    end
    return c
end

"One input's generated marginal-utility basis: `Q` (n×m), `C` (m×s_gen, the identity without compression) and the largest dropped residual."
struct Generated{P}
    Q       :: Matrix{P}
    C       :: Matrix{P}
    dropped :: P
end

"The basis a compression state finalises: `C` padded to `Q`'s width, or the identity when `Q` is the sequence itself."
function _finalise(st::_CompressionState{P}, compress::Bool) where {P}
    m = size(st.Q, 2)
    C = compress ? reduce(hcat, (append!(c, zeros(P, m - length(c))) for c in st.C); init = Matrix{P}(undef, m, 0)) :
                   Matrix{P}(I, m, m)
    return Generated(st.Q, C, st.dropped)
end

"""Generate and compress every input's marginal-utility sequence in lockstep from `seeds`, one `advance`
per column, stopping at `s_gen`, the first count at which every sequence satisfies the stop rule
(`T−1` otherwise, or when `truncate` or `demeaned` is off); without compression `Q` is the sequence
itself. Returns the bases by input and `s_gen`.
"""
function _generate(advance, in_names, seeds::Dict{Symbol, Vector{P}}, n::Int, T::Int,
                   demeaned::Bool, truncate::Bool, compress::Bool, tol, drop_tol) where {P}
    st    = Dict(i => _CompressionState(Matrix{P}(undef, n, 0), Vector{Vector{P}}(undef, 0), zero(P)) for i in in_names)
    seeds = Dict(i => copy(seeds[i]) for i in in_names)
    norm0 = Dict(i => maximum(abs, seeds[i]) for i in in_names)
    drop0 = Dict(i => drop_tol * norm(seeds[i]) for i in in_names)
    norms = Dict(i => Vector{P}(undef, 0) for i in in_names)
    s_gen = T - 1
    for k in 0:(T - 2)
        for i in in_names
            push!(norms[i], maximum(abs, seeds[i]))
            compress ? push!(st[i].C, _compress!(st[i], seeds[i], drop0[i])) :
                       (st[i].Q = hcat(st[i].Q, seeds[i]))
        end
        if truncate && demeaned && k ≥ _HYSTERESIS - 1 && all(i -> _below_tol(norms[i], norm0[i], tol), in_names)
            s_gen = k + 1
            break
        end
        k < T - 2 && for i in in_names
            seeds[i] = advance(seeds[i], k == 0)
        end
    end
    return Dict(i => _finalise(st[i], compress) for i in in_names), s_gen
end

"The dropped-columns term: the last `_HYSTERESIS` column maxima extrapolated geometrically past `s_gen` by their mean ratio; a ratio not below one leaves the tail unbounded."
function _dropped_columns(cmax::AbstractVector)
    g = let first = cmax[end - _HYSTERESIS + 1], last = cmax[end]
        first > 0 ? (last / first)^(1 / (_HYSTERESIS - 1)) : zero(eltype(cmax))
    end
    return g < 1 ? cmax[end] * g / (1 - g) : oftype(cmax[end], Inf)
end

"One input's basis read through the V-seeded sweeps: `G = ΦQ` and each output's partial along `Q`'s columns."
struct Basis{P}
    gen :: Generated{P}
    G   :: Matrix{P}
    Ẏ   :: Dict{Symbol, Vector{P}}
end

"""The V-seeded sweeps over every input's basis, `n_dual` directions at a time, `𝟙` leading the first
batch when demeaned for the slow term's `ρ`: the bases read and `ρ` by output.
"""
function _v_seeded_bases(vchain, env_ss, V_ss, Λ_ss, out_names, gen::Dict{Symbol, Generated{P}}, in_names,
                         demeaned::Bool, n::Int, n_dual::Int; seated::Bool) where {P}
    bases, ρ = Dict{Symbol, Basis{P}}(), Dict{Symbol, P}()
    for input in in_names
        Q    = gen[input].Q
        cols = [j == 0 ? ones(P, n) : Q[:, j] for j in (1 - demeaned):size(Q, 2)]
        res  = _v_seeded_columns(vchain, env_ss, V_ss, Λ_ss, out_names, cols, n, n_dual, P; seated)
        seated |= !isempty(cols)
        demeaned && foreach(o -> (ρ[o] = res.Ẏ[o][1]), out_names)
        bases[input] = Basis(gen[input], res.G[:, (1 + demeaned):end],
                             Dict(o => res.Ẏ[o][(1 + demeaned):end] for o in out_names))
    end
    return bases, ρ
end

# Assembly #
#----------#

"""One `(input, output)` pair's fake-news matrix from the compressed sequences — the boundary row
through `C` with the slow term, the interior through `E⁰` and the compressed sweeps, columns past
`s_gen` slow-only, rows past `t_star` dropped — and its error estimate, not a bound.
"""
function _pair_F(x::XSeeded{P}, E::Expectations{P}, b::Basis{P}, output::Symbol, β, slow, ρ,
                 demeaned::Bool, compress::Bool, s_gen::Int, T::Int) where {P}
    F = zeros(P, T, T)
    F[1, 1] = x.∂y∂X[output]
    T > 1 || return F, zero(P)
    E0, t_star = E.E0[output], E.t_star
    @views mul!(F[2:T, 1], transpose(E0), x.Ψ)
    m    = size(b.gen.Q, 2)
    maxG = m == 0 ? zero(P) : maximum(abs, b.G)
    H    = mul!(Matrix{P}(undef, t_star, m), transpose(@view(E0[:, 1:t_star])), b.G)
    HC   = compress ? H * b.gen.C : H
    cmax = Vector{P}(undef, s_gen)
    for s in 1:(T - 1)
        if s ≤ s_gen
            F[2:t_star + 1, s + 1] = @view(HC[:, s])
            F[1, s + 1] = transpose(b.Ẏ[output]) * @view(b.gen.C[:, s]) + (demeaned ? slow * ρ[output] : zero(P))
            cmax[s]     = maximum(abs, @view(F[2:T, s + 1]))
        else
            F[1, s + 1] = slow * ρ[output]
        end
        slow *= β
    end
    err = sum(@view(E.norms[output][t_star + 1:T - 1])) * maxG +
          (s_gen < T - 1 ? _dropped_columns(cmax) : zero(P)) +
          b.gen.dropped * maximum(E.norms[output]) * maxG
    return F, err
end

# The driver #
#------------#

"""Sequence-space Jacobians of the block's moments in its `env` inputs, for a block with one scalar
discount: the same `J` as `compute_fake_news_ssj` at the same base point, a `Dict` keyed by
`(input, output)` of `T×T` matrices at the block's precision — rows output dates, columns shock
dates, index 1 date 0 on both — bare for a single pair. One Dual sweep per `n_dual` inputs reads the
X-seeded partials; the V-seeded sweeps carry the marginal-utility bases `n_dual` directions at a
time. `generator` advances the marginal-utility sequence: `:envelope` (default) by the closed form
`Ẽ_{k+1} = β · forward_adjoint!(Ẽ_k)`, exact in the envelope class; `:tangent` by the chain's own
value tangent, one chunk-1 V-seeded sweep per column, exact for every chain with dual tangents.
`verify = :identity` checks the envelope identity on one seeded direction before any work, refusing
above `envelope_tol` under `:envelope` and reporting `envelope_residual` under `:tangent`; `:none`
skips it. A block whose `forward_adjoint!(stage, 𝟙)` is not `𝟙` to `10·eps(P)·n` runs raw sequences
to full length with no slow term; with demeaning, `tol` and `drop_tol` (default `tol`) decide
truncation — `s_gen` and `t_star`, the first length at which the last four demeaned norms of every
sequence fall below `tol` times its first and keep falling — and compression, residuals below
`drop_tol·‖Ẽ⁰₀‖` dropped; `compress = false` keeps the sequence as the basis and `truncate = false`
runs it full. The report counts the sweeps and kernel applications and carries `error_estimate`.
"""
function envelope_fake_news(stage::AbstractStage, env_ss, T::Int; inputs=nothing, outputs=nothing, n_dual::Int=DEFAULT_N_DUAL,
                            tol=nothing, drop_tol=nothing, envelope_tol=nothing, compress::Bool=true,
                            truncate::Bool=true, verify::Symbol=:identity, generator::Symbol=:envelope)
    who = "envelope_fake_news"
    verify in (:identity, :none) || throw(ArgumentError("$who: verify = :$verify; this driver verifies by :identity or not at all — the battery runs as the separate call `envelope_battery`."))
    generator in (:envelope, :tangent) || throw(ArgumentError("$who: generator = :$generator; the marginal-utility sequences are generated by :envelope or :tangent."))
    (; P, n, β, V_ss, Λ_ss, in_names, out_names) = _envelope_setup(who, stage, env_ss, T, inputs, outputs)
    tol, drop_tol, et = _tolerances(who, P, tol, drop_tol, envelope_tol)
    Λf       = vec(_on_host(Λ_ss))
    vchain   = with_eltype(stage, Dual{EnvelopeTag, P, n_dual})
    verified = verify !== :none
    envelope_residual = verified ?
        _identity_check(who, stage, vchain, β, env_ss, V_ss, Λ_ss, out_names, n, n_dual, generator, et, P) : nothing
    X        = _x_seeded(stage, env_ss, V_ss, Λ_ss, in_names, out_names, n_dual, P)
    demeaned = _stochastic_kernel(stage, Λ_ss, n)
    E        = _expectations(stage, out_names, T, n, Λf, demeaned, truncate, tol, P)
    m_u      = Dict(i => transpose(X[i].u_X) * Λf for i in in_names)
    seeds    = Dict(i => (demeaned ? X[i].u_X .- m_u[i] : X[i].u_X) for i in in_names)
    advance  = _advance(generator, stage, env_ss, V_ss, Λ_ss, out_names, β, n, P)
    gen, s_gen = _generate(advance, in_names, seeds, n, T, demeaned, truncate, compress, tol, drop_tol)
    bases, ρ   = _v_seeded_bases(vchain, env_ss, V_ss, Λ_ss, out_names, gen, in_names, demeaned, n, n_dual; seated = verified)
    by_pair, error_estimate = Dict{Tuple{Symbol, Symbol}, Matrix{P}}(), zero(P)
    for input in in_names, output in out_names
        F, err = _pair_F(X[input], E, bases[input], output, β, m_u[input], ρ, demeaned, compress, s_gen, T)
        by_pair[(input, output)] = J_from_F(F)
        error_estimate += err
    end
    _leave_at_steady_state!(stage, V_ss, Λ_ss)
    report = _report(in_names, out_names, gen, E, s_gen, T, n_dual, verified, generator, demeaned,
                     envelope_residual, error_estimate)
    return (; J = _wrap_result(_at_precision(stage, by_pair)), report)
end

"The checks that read only the block, the discount, and the base point the setup seats; a block outside the class is refused before any solve."
function _envelope_setup(who, stage::AbstractStage, env_ss, T::Int, inputs, outputs)
    T ≥ 1 || throw(ArgumentError("$who: T must be at least 1"))
    _assert_endomorphism(stage, who)
    _output_names(who, stage, outputs); _check_tangent_grade(who, stage.spec, :dual)
    β = _scalar_discount(stage)
    (; V_ss, Λ_ss, in_names, out_names) = _derivative_service_setup(who, stage, env_ss, inputs, outputs, :dual)
    return (; P = primal_eltype(eltype(stage)), n = prod(layout_size(end_layout(stage))), β,
              V_ss, Λ_ss, in_names, out_names)
end

"The three tolerances at the block's precision, defaults filled; `tol` and `envelope_tol` below `eps(P)` are refused."
function _tolerances(who, ::Type{P}, tol, drop_tol, envelope_tol) where {P}
    tol = P(something(tol, _default_tol(P)))
    tol ≥ eps(P) || error("$who: tol $tol is narrower than eps($P) = $(eps(P)); no sequence test could resolve a decay that finely.")
    et = P(something(envelope_tol, 100 * tol))
    et ≥ eps(P) || error("$who: envelope_tol $et is narrower than eps($P) = $(eps(P)); the identity check could not read a tangent that finely.")
    return tol, P(something(drop_tol, tol)), et
end

"The report: each basis's width, the generation and truncation lengths, each sequence's tail ratio, and the sweep and kernel-application counts from the sizes."
function _report(in_names, out_names, gen, E::Expectations, s_gen::Int, T::Int, n_dual::Int, verified::Bool,
                 generator::Symbol, demeaned::Bool, envelope_residual, error_estimate)
    m              = Dict(i => size(gen[i].Q, 2) for i in in_names)
    advances       = length(in_names) * max(s_gen - 1, 0)
    tangent_sweeps = generator === :tangent ? advances : 0
    v_sweeps       = sum(i -> cld(m[i] + demeaned, n_dual), in_names; init = 0)
    return (; m, s_gen, t_star = E.t_star, lambda2 = Dict(o => _norm_ratio_tail(E.E0[o]) for o in out_names),
              demeaned, envelope_residual, error_estimate,
              sweeps = verified + cld(length(in_names), n_dual) + tangent_sweeps + v_sweeps,
              kernel_applies = verified + length(out_names) * max(T - 2, 0) + advances - tangent_sweeps,
              generator, tangent_sweeps)
end

_leave_at_steady_state!(stage::AbstractStage, V_ss, Λ_ss) =
    (copyto!(V_start_buffer(stage), V_ss); copyto!(Λ_end_buffer(stage), Λ_ss); nothing)

_columns(vecs::AbstractVector, ::Type{P}, n::Int) where {P} =
    isempty(vecs) ? Matrix{P}(undef, n, 0) : stack(v -> vec(_on_host(v)), vecs)

_norm_ratio_tail(Ecols::AbstractMatrix) =
    size(Ecols, 2) < 2 ? convert(eltype(Ecols), NaN) :
    maximum(abs, @view(Ecols[:, end])) / maximum(abs, @view(Ecols[:, end - 1]))

# The verification battery #
#--------------------------#

"""The smooth direction on the block's end layout, `sin(2π(x − x_min)/(x_max − x_min))` on the first
continuous-grid axis and one on every other: the direction a grid-spacing convergence test reads
for a block envelope-adjoint only to its spacing.
"""
function _smooth_direction(stage::AbstractStage)
    l  = end_layout(stage)
    P  = primal_eltype(eltype(stage))
    sz = layout_size(l)
    w  = ones(P, sz)
    pos = findfirst(r -> r isa GriddedContinuous, l.axes)
    pos === nothing && return vec(w)
    a          = axis_grid(l, axisnames(l)[pos])
    amin, amax = first(a), last(a)
    s          = @. sin(2 * P(π) * (a - amin) / (amax - amin))
    return vec(w .* reshape(s, ntuple(k -> k == pos ? length(s) : 1, length(sz))))
end

"A tangent or a residual that is not finite is refused with an error naming the block's precision, so the battery never returns one."
function _refuse_unless_finite(who::AbstractString, ::Type{P}, quantities...) where {P}
    for q in quantities
        (q isa AbstractArray ? all(isfinite, q) : isfinite(q)) ||
            error("$who: a tangent computed at $P is not finite; the battery refuses rather than return a non-finite residual.")
    end
    return nothing
end

"""Residuals of the identities the envelope driver rests on, each relative to its own scale, at the
block's precision. On the two seeded directions `w`: `envelope`, the envelope identity's residual
`‖𝐁ᵀw − β·forward_adjoint!(w)‖∞/‖w‖∞`, and `envelope_smooth`, the same on `_smooth_direction`;
`reciprocity[input]`, the mixed-partial identity `⟨Λ_ss, D_V u_X[w]⟩` against `β⟨Ψ, w⟩` over the larger
side, `D_V u_X[w]` the central difference of the X-seeded `u_X` at `V_ss ± h·w`, `h = 1e-5·‖V_ss‖∞/‖w‖∞`.
On the seeded pair `a, b`: `phi_symmetry`, `|aᵀΦb − bᵀΦa| / (‖a‖‖Φb‖)`; beside them `phi_ones`,
`‖Φ𝟙‖∞` over the largest seeded `‖Φq‖∞`, and `phi_quadratic`, the worst negative part of `qᵀ(Φq)`
over every seeded direction scaled by `‖q‖‖Φq‖`. The five directions come off one
`MersenneTwister(0)` stream and ride batches of `n_dual` V-seeded sweeps beside the smooth one; `T`
is the caller's horizon, read by none. At `Float32` the envelope residual is checked at `1e-5`, and a
non-finite quantity is refused; every other bar is the caller's.
"""
function envelope_battery(stage::AbstractStage, env_ss, T::Int;
                          inputs=nothing, outputs=nothing, n_dual::Int=DEFAULT_N_DUAL)
    who = "envelope_battery"
    (; P, n, β, V_ss, Λ_ss, in_names, out_names) = _envelope_setup(who, stage, env_ss, T, inputs, outputs)
    Λf = vec(_on_host(Λ_ss))

    # One `MersenneTwister(0)` stream: the pair of directions first, then the symmetry pair, then the
    # smooth direction, which is read off the grid rather than drawn.
    rng            = MersenneTwister(0)
    (w1, w2, a, b) = (randn(rng, P, n), randn(rng, P, n), randn(rng, P, n), randn(rng, P, n))
    dirs           = [ones(P, n), w1, w2, a, b, _smooth_direction(stage)]

    # The value tangents `BᵀW` feed the envelope identity, the images `Φ` the quadratic-form tests.
    vchain = with_eltype(stage, Dual{EnvelopeTag, P, n_dual})
    (; value, G) = _v_seeded_columns(vchain, env_ss, V_ss, Λ_ss, out_names, dirs, n, n_dual, P; seated = false)
    BᵀW, Φ = value, G
    _refuse_unless_finite(who, P, BᵀW, Φ)

    # The envelope identity on the two seeded directions and on the smooth one, against the block's own `β`-free adjoint.
    envelope = [maximum(abs, @view(BᵀW[:, j]) .- β .* _adjoint_host(stage, dirs[j], Λ_ss)) /
                maximum(abs, dirs[j]) for j in 2:3]
    envelope_smooth = maximum(abs, @view(BᵀW[:, 6]) .- β .* _adjoint_host(stage, dirs[6], Λ_ss)) /
                      maximum(abs, dirs[6])
    if P === Float32 && maximum(envelope) > P(1e-5)
        error("$who: at $P the envelope identity fails on a seeded direction at relative " *
              "residual $(maximum(envelope)), above the $P bar of $(P(1e-5)) the battery checks it at.")
    end

    # Φ𝟙 against the largest seeded image; the seeded pair's reciprocity; qᵀ(Φq) over the seeded directions.
    phi_ones      = maximum(abs, @view(Φ[:, 1])) /
                    maximum(j -> maximum(abs, @view(Φ[:, j])), 2:6)
    phi_symmetry  = abs(transpose(a) * @view(Φ[:, 5]) - transpose(b) * @view(Φ[:, 4])) /
                    (norm(a) * norm(@view(Φ[:, 5])))
    phi_quadratic = maximum(max(zero(P), -(transpose(dirs[j]) * @view(Φ[:, j])) /
                                    (norm(dirs[j]) * norm(@view(Φ[:, j])))) for j in 2:6)

    # The mixed-partial identity per input on the same two directions — Ψ from one X-seeded sweep, D_V u_X from four more at ±h.
    reciprocity = Dict(input => Vector{P}(undef, 0) for input in in_names)
    for chunk in Iterators.partition(in_names, n_dual)
        chain_X = with_eltype(stage, Dual{EnvelopeTag, P, length(chunk)})
        Ψ = Dict(input => x.Ψ for (input, x) in
                 zip(chunk, _x_seeded_sweep!(chain_X, env_ss, V_ss, Λ_ss, out_names, Tuple(chunk))))
        for w in (w1, w2)
            h  = P(1e-5) * (maximum(abs, V_ss) / maximum(abs, w))
            hw = _on_device(stage, reshape(w, axes(V_ss)))
            up = _x_seeded_sweep!(chain_X, env_ss, V_ss .+ h .* hw, Λ_ss, out_names, Tuple(chunk))
            um = _x_seeded_sweep!(chain_X, env_ss, V_ss .- h .* hw, Λ_ss, out_names, Tuple(chunk))
            for (k, input) in enumerate(chunk)
                lhs = transpose(Λf) * ((up[k].u_X .- um[k].u_X) ./ 2h)
                rhs = β * (transpose(Ψ[input]) * w)
                _refuse_unless_finite(who, P, up[k].u_X, um[k].u_X, Ψ[input], lhs, rhs)
                push!(reciprocity[input], abs(lhs - rhs) / max(abs(lhs), abs(rhs)))
            end
        end
    end

    _refuse_unless_finite(who, P, envelope..., envelope_smooth, phi_ones, phi_symmetry, phi_quadratic,
                          (reciprocity[input] for input in in_names)...)

    _leave_at_steady_state!(stage, V_ss, Λ_ss)
    return (; envelope, envelope_smooth, phi_ones, phi_symmetry, phi_quadratic, reciprocity)
end

"A closure's declared axes and env-dependence, read from its signature once per closure type; a multi-method, positional or slurping shape is refused by name."
declared_names_env(closure; drop::Tuple = (), prefix::Tuple = ()) =
    get!(() -> _declared_names_env(closure, drop, prefix), _SIGNATURES, (typeof(closure), drop, prefix))

const _SIGNATURES = Dict{Tuple{DataType, Tuple, Tuple}, Tuple{Tuple, Bool}}()

function _declared_names_env(closure, drop::Tuple, prefix::Tuple)
    ms = collect(methods(closure))
    fieldcount(first(ms).sig) > 1 &&
        error("dependency closure takes positional arguments; declare its deps as keyword arguments — `(; dep…[, env]) -> …`.")
    length(ms) == 1 || error("dependency closure must have a single method; got $(length(ms)).")
    kws = Tuple(Base.kwarg_decl(first(ms)))
    any(k -> endswith(String(k), "..."), kws) &&
        error("dependency closure slurps keyword args (`; kwargs...`); declare the explicit deps.")
    env  = :env in kws
    axes = Tuple(filter(n -> n !== :env && !(n in drop), kws))
    check_env_read_if_declared(closure)
    return ((prefix..., axes...), env)
end

# The sources #
#-------------#

"A marker naming an `env` field a spec field resolves from."
struct FromEnv
    key :: Symbol
end

"A spec field's value at `env`: a literal passes through, a `FromEnv` marker is looked up."
resolve(val, env)            = val
resolve(fe::FromEnv, env)    = env[fe.key]
# A `FromEnv` marker survives a resolve with no env.
resolve(fe::FromEnv, ::Nothing) = fe

_source_names_env(p::Function) = declared_names_env(p)
_source_names_env(::FromEnv) = ((), true)
_source_names_env(::Any)     = ((), false)

"A payload taking one `NamedTuple` of its declared names — the dep axes and, when read, `env` — in `Names` order."
struct RuntimePayload{Names, Env, F} <: Function
    f :: F
end

RuntimePayload{Names, Env}(f::F) where {Names, Env, F} = RuntimePayload{Names, Env, F}(f)

RuntimePayload(f, names::Tuple, env::Bool) = RuntimePayload{env ? (names..., :env) : names, env}(f)

(p::RuntimePayload{Names})(; kwargs...) where {Names} = p.f(NamedTuple{Names}(map(k -> kwargs[k], Names)))

_source_names_env(::RuntimePayload{Names, Env}) where {Names, Env} = (Tuple(filter(!=(:env), Names)), Env)
_dep_closure(::RuntimePayload) = nothing

_sel(::Val{Names}, nt::NamedTuple) where {Names} = NamedTuple{Names}(nt)

"One user parameter, its declared names and env-dependence in the type domain; `Shape` `:scalar`, or `:matrix` for one `M[after, before]` block per dep combination."
struct Source{Shape, Deps, Env, P}
    payload :: P
end

Source{Shape, Deps, Env}(payload::P) where {Shape, Deps, Env, P} =
    Source{Shape, Deps, Env, P}(payload)

function Source{Shape}(payload) where {Shape}
    names, env = _source_names_env(payload)
    return Source{Shape, names, env}(payload)
end
Source{Shape}(s::Source{Shape}) where {Shape} = s

# The Sources API #
#-----------------#

"Evaluate a source at one dep combination: a constant or `FromEnv` resolves against `env`, a closure is called with `combo` and, if declared, `env`."
evaluate(s::Source{Shape, Deps, Env}, combo, env) where {Shape, Deps, Env} =
    _call(s.payload, combo, env, Val(Env))

_call(payload, _combo, env, ::Val) = resolve(payload, env)
_call(fn::Function, combo, env, ::Val{true})  = fn(; combo..., env)
_call(fn::Function, combo, env, ::Val{false}) = fn(; combo...)
# A payload takes its `NamedTuple` as built, never splatted to keywords and gathered back.
_call(p::RuntimePayload{Names}, combo, env, ::Val{true})  where {Names} = p.f(NamedTuple{Names}(merge(combo, (; env))))
_call(p::RuntimePayload{Names}, combo, env, ::Val{false}) where {Names} = p.f(NamedTuple{Names}(combo))

declared_names(::Source{Shape, Deps}) where {Shape, Deps} = Deps

"The dep axes a source varies along, in layout order; a name neither an axis nor `reserved` is refused by name."
function declared_deps(s::Source, dep_layout::GriddedLayout; reserved::Tuple = ())
    names, kws = axisnames(dep_layout), declared_names(s)
    bad = setdiff(kws, names, reserved, (:env,))
    isempty(bad) ||
        error("dependency closure kwarg `$(first(bad))` is not a layout axis $(names), `:env`, nor a reserved name $(reserved).")
    return Tuple(a for a in names if a in kws && !(a in reserved))
end

reads_env(::Source{Shape, Deps, Env}) where {Shape, Deps, Env} = Env

"The `env` keys a source reads, which `effective_env_slice` collects: a `FromEnv`'s key, the union over a payload's captures and a tuple's elements, none for a closure or a constant, and for a payload type defined elsewhere whatever its own method returns."
env_keys(::Any)         = ()
env_keys(fe::FromEnv)   = (fe.key,)
env_keys(s::Source)     = env_keys(s.payload)
env_keys(p::RuntimePayload) =
    _flatmap(env_keys, ntuple(i -> getfield(p.f, i), fieldcount(typeof(p.f))))
env_keys(ts::Tuple)     = _flatmap(env_keys, ts)

"Warn when `closure` declares an `env` keyword its lowered body never mentions; a shape this cannot read goes unreported."
function check_env_read_if_declared(closure)
    mentions(x, k::Int) =
        x isa Core.SlotNumber ? x.id == k :
        x isa Expr            ? any(a -> mentions(a, k), x.args) :
        x isa Core.GotoIfNot  ? mentions(x.cond, k) :
        x isa Core.ReturnNode && isdefined(x, :val) && mentions(x.val, k)
    # The body a keyword-argument shim forwards to: its one capture, or the global it names.
    shim_body(fn) = fieldcount(typeof(fn)) == 1 ? getfield(fn, 1) : Base.bodyfunction(only(methods(fn)))

    kws = try Base.kwarg_decl(only(methods(closure))) catch; return nothing end
    :env in kws || return nothing
    body = try only(code_lowered(shim_body(closure))) catch; return nothing end
    k    = findfirst(==(:env), body.slotnames)
    (k === nothing || any(st -> mentions(st, k), body.code)) && return nothing
    @warn "HouseholdStages: the dependency closure at $(_closure_site(closure)) declares an `env` " *
        "keyword argument but never reads it, so its field is refilled on every sweep that changes " *
        "`env` instead of being filled once at construction; drop `env` from its arguments."
end

"The user-written closure behind a source, or `nothing` for a payload the package builds, so a warning never names a package line."
_dep_closure(fn::Function) = fn
_dep_closure(s::Source)    = _dep_closure(s.payload)
_dep_closure(::Any)        = nothing

# Preference building blocks — CRRA felicity #
#============================================#

"CRRA flow utility `c^(1-σ)/(1-σ)`, `log c` at `σ = 1`, `-Inf` at `c`'s type for `c ≤ 0`."
@inline u_crra(c, σ::Real) = (cf = float(c); cf <= 0 ? oftype(cf, -Inf) : σ == 1 ? log(cf) : (cf^(1 - σ)) / (1 - σ))
@inline u_crra(c, ::Val{σ}) where {σ} = u_crra(c, σ)

"CRRA preferences with the curvature in the type parameter, callable as `u(; c)` like a utility closure, with `marginal` and `marginal_inverse`; `log` is `CRRA(1)`."
struct CRRA{σ} <: Function end

CRRA(σ::Real) = CRRA{σ}()

@inline (u::CRRA{σ})(; c) where {σ} = u_crra(c, σ)

"`u′(c)` of a `CRRA` utility."
@inline marginal(::CRRA{σ}, c) where {σ} = c^(-σ)

"`(u′)⁻¹(m)` of a `CRRA` utility: the consumption at marginal utility `m`."
@inline marginal_inverse(::CRRA{σ}, m) where {σ} = m^(-1/σ)

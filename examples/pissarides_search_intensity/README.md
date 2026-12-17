# Pissarides (2000), *Equilibrium Unemployment Theory*, ch. 5, "Search Intensity and Job Advertising"

## Mechanism

A risk-neutral worker who does not save is employed or unemployed. An unemployed worker chooses
its search intensity s at a convex cost σ(s) = σ₀·s^(1+γ)/(1+γ) and receives z; an employed one
earns the wage w, and its job ends with probability δ. Hires come from a matching function in
efficiency units of search, m(s̄u, v) = A·(s̄u)^η·v^(1−η), where s̄ is the average intensity and
θ = v/u the tightness. A unit of search therefore finds a job with probability
λ = m/(s̄u) = A·(θ/s̄)^(1−η), and a worker searching at s finds one with probability s·λ. The worker
takes λ as given and sets σ′(s) = λ·β·(W − U): tightness raises the return to searching, and
others' search lowers it by crowding the matching function.

The block is the worker's problem. The wage, the tightness and the average intensity are the
caller's; the paper's firm-side choice of job advertising and its Nash-bargained wage are left
out. `steady_state.jl` sets s̄ to the intensity the worker chooses, the symmetric equilibrium,
and closes θ by free entry at a given wage.

## Chain

```julia
earn ∘ search ∘ discount
```

over `emp ∈ (:unemp, :emp)`.

| Stage | Role |
|---|---|
| `UtilityStage` | w when employed, z when unemployed. |
| `MixingStage` (`:emp`) | The unemployed choose the job-finding probability p = s·λ, a lottery between finding a job and not, at cost σ(p/λ), λ from `env`. Both branches separate the employed at δ, so their choice is degenerate. |
| `TimeDiscountingStage` | Discounts by β. |

In values, U = z − σ(s) + β·[sλ·W + (1 − sλ)·U] and W = w + β·[(1 − δ)·W + δ·U]. The block chooses
p rather than s, which is the same problem since p = s·λ at a given λ; p is capped at 1.

The block uses `MixingStage` rather than `SearchMatchingStage`. The latter prices the
probability by the cost (1 − p)·log(1 − p) + p scaled by 1/θ, which is not σ(s) at p = s·λ, and it
has no average intensity for the worker's search to be crowded by.

## Results

β = 0.99, w = 1, z = 0.4, δ = 0.05, σ₀ = 1, γ = 1, A = 0.5, η = 0.5:

```
      θ        s*        λ        p*   unemployment   δ/(δ+p*)        ΣΛ
   0.25    0.8917   0.2647    0.2361         0.1748     0.1748   1.000000
   0.50    0.9428   0.3641    0.3433         0.1271     0.1271   1.000000
   1.00    0.9827   0.5044    0.4957         0.0916     0.0916   1.000000
   2.00    1.0132   0.7025    0.7118         0.0656     0.0656   1.000000

At θ = 1, doubling the others' intensity lowers λ from 0.5044 to 0.3566 and one worker's s* from 0.9827 to 0.9398.

Free entry at w = 1.0, y = 1.2, κ = 1.0:
  θ/s̄ = 2.7684, q = 0.3005, λ = 0.8319
  s* = 1.0256, p* = 0.8532, θ = v/u = 2.8393, unemployment = 0.0554, ΣΛ = 1.000000
```

Search intensity rises with tightness, and the job-finding probability rises faster, since it is
intensity times λ. Unemployment in the stationary distribution equals the flow steady state
δ/(δ + p*). Crowding is the externality: when others search harder, each unit of one's own
search finds fewer jobs, and the worker searches less. Under free entry, κ = q·β·J with
J = (y − w)/(1 − β(1 − δ)) fixes tightness per efficiency unit of search, θ/s̄, so λ is set by
the firm side alone, and vacancies follow search: v/u = (θ/s̄)·s*.

## Run

```bash
julia --project=. examples/pissarides_search_intensity/steady_state.jl
```

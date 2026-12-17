# Pissarides (1992), "Loss of Skill During Unemployment and the Persistence of Employment Shocks"

## Mechanism

A risk-neutral worker lives two periods. It enters young, skilled and unemployed; each period, if
unemployed, it chooses a job-finding probability at a search cost that falls with market tightness
θ, and a job lasts one period, paying the worker a share φ of output. A worker unemployed while
young loses its skill, so if it is still searching when old it produces and earns less, and it
searches less hard. Firms open vacancies until the cost κ equals the vacancy-filling rate times the
firm's expected value of a match, which falls as the pool of searchers becomes less skilled. A
spell of high unemployment therefore leaves next period's searchers less skilled, job creation
falls, and unemployment persists. The free-entry closure of θ is the caller's, in `steady_state.jl`.

## Chain

```julia
search_and_match ∘ earn ∘ lose_skill ∘ discount ∘ age ∘ enter
```

over `(skill, emp, age)`, `skill ∈ (:high, :low)`, `emp ∈ (:unemp, :emp)`, `age ∈ (1, 2)`.

| Stage | Role |
|---|---|
| `SearchMatchingStage` | Every job ends (separation 1); the unemployed choose a job-finding probability at a cost scaled by 1/θ, θ from `env`. Carries the matches by skill and unemployment by age. |
| `UtilityStage` | The wage φ·y_skill when employed, b when unemployed. |
| `MarkovStage` (`:skill`) | A young worker who is unemployed loses its skill. |
| `TimeDiscountingStage` | Discounts by β. |
| `AdvanceAgeStage` | The young become old; the old leave with no continuation value. |
| `EntryStage` | A cohort of mass 1/2 enters young, skilled and unemployed. |

The steady state iterates θ to free entry, `θ = (A·J̄/κ)^(1/η)` with `J̄ = (1 − φ)·E[y | matched]`.
The transition imposes `θ_1 = θ*/2` and iterates the path θ_2, θ_3, … to free entry period by
period with `solve_transition_given_env_path!`.

## Results

β = 0.9, y = (1.0, 0.6), φ = 0.5, b = 0.2, κ = 0.25:

```
ΣΛ = 1.000000   θ* = 0.9473
unemployment young / old = 0.1493 / 0.2449   unskilled among the old = 0.1493
p*: young skilled 0.7013, old skilled 0.6122, old unskilled 0.2708

period   θ (free entry)   unemployment   unskilled old   |   unemployment, θ held at θ*
     1           0.4737         0.6205          0.1493   |       0.6191
     2           0.8985         0.4543          0.2746   |       0.4365
     3           0.9437         0.3988          0.1590   |       0.3942
     4           0.9471         0.3946          0.1500   |       0.3942
     5           0.9473         0.3942          0.1494   |       0.3942
```

Unskilled old workers search far less (p* = 0.27 against 0.61 for skilled old workers). After a
one-period collapse of job creation, the share of unskilled old workers nearly doubles in period 2;
with tightness held fixed, unemployment stays above its steady state for one period, through the
weaker search of the unskilled. With free entry the less skilled pool also lowers tightness in
period 2 (0.899 against 0.947), so unemployment is higher there (0.454 against 0.437) and still
above the steady state in period 3: loss of skill makes an employment shock persist, and the
thin-market feedback on job creation spreads it further.

## Run

```bash
julia --project=. examples/pissarides/steady_state.jl
```

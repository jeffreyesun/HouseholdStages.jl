# HouseholdStages

This is a Julia library for implementing the **household block** of heterogeneous-agent macro
models. It works by decomposing the block into stages and providing
efficient and general methods for implementing and composing many different types of stages.

**Contents**

- [Getting Started](#getting-started)
  - [Install](#install)
  - [Worked example — Aiyagari steady state](#worked-example--aiyagari-steady-state)
  - [Further Examples](#further-examples)
- [Mathematical Framework](#mathematical-framework)
- [Building and Using Stages](#building-and-using-stages)
  - [Layouts](#layouts)
  - [Stages](#stages)
  - [Compositors: temporal `∘` and parallel `⊕`](#compositors-temporal--and-parallel-)
  - [Moments and stored policies](#moments-and-stored-policies)
  - [Dependencies on mean-field and idiosyncratic state](#dependencies-on-mean-field-and-idiosyncratic-state)
  - [Partial-Equilibrium Solvers](#partial-equilibrium-solvers)
  - [Sequence-Space Utilities (Fake-News Algorithm)](#sequence-space-utilities-fake-news-algorithm)
- [Further Capabilities](#further-capabilities)
  - [Automatic Differentiation](#automatic-differentiation)
  - [Running on GPU](#running-on-gpu)
  - [Current limitations](#current-limitations)
  - [License](#license)

This package makes it easy to implement, for example, an OLG household block in which households differ by age, income, wealth, health status, and location, the transition probabilities of health status depend on location, and the household makes joint forward-looking saving and migration decisions, subject to credit constraints and moving costs, under rational expectations. Please see `EXAMPLES.md` for further examples of the scope of this package in terms of real published papers.

If you use this package, I request that you cite the paper ["Household Stages" (Sun 2026)](https://www.jeffreyesun.com/household_stages.pdf).

If you are a user of the SSJ Toolkit, I also provide [a fork](https://github.com/jeffreyesun/sequence-jacobian) of that package which provides an interface to HouseholdStages.jl through a `SunStageBlock` object.

The library provides:

1. Optimized primitive stages:
   - Markov shock
   - Deterministic update of wealth or other continuous variable
   - Discrete or continuous choice
   - Continuous choice over Markov transitions, such as rational inattention, endogenous search effort, and more.

2. **Segmentation** machinery to allow stages to depend on idiosyncratic states *arbitrarily*. For example:
   - Migration costs can depend on an individual's age, income, or anything.
   - Income transition probabilities can depend on age, race, wealth, or anything.
   - Any stage parameter can depend on any idiosyncratic state.

3. **Mean-field** machinery to allow stages' rewards, parameters, transition probabilities, etc., to depend on ambient variables such as prices, market tightnesses, endogenous amenities, parameters, etc.

4. **Moments** and **stored policy** machinery to report user-defined aggregate moments, such as aggregate demand, as well as their disaggregated integrands.

5. Two **combinators** which allow stages to be combined into composite stages:
   - Temporal composition `∘`, representing "one stage happening after another"
   - Parallel composition (direct sum) `⊕`, representing "two different stages happening to two distinct sub-populations (such as renters and homeowners)"

These combinators are fully **compositional**. (In abstract language, stages form a kind of compositional algebra, a symmetric monoidal category, `Stage` which is closed under these combinators.) That means that compositions of compositions of stages are supported. For example, households could choose whether to be renters or homeowners, and only renters could get a whether-to-move choice stage, renters who move could get a pay-monetary-moving-cost stage followed by a location-choice stage, post-move renters and non-moving renters could then be combined back into "renters", and renters could get a homebuying-choice stage. The composition algebra can express this very succinctly.

6. **Dispatch** to different types, including:
   - `Float64` or `Float32` precision
   - `Dual` types for forward-mode automatic differentiation
   - `CUArray` for GPU computation, with optimized GPU kernels also included

7. **Sequence-space-Jacobian** (SSJ) machinery to efficiently compute SSJs, either around a single steady state or along a transition path.

8. Automatic **algorithm selection**, such as divide-and-conquer for continuous choice variables. This includes detection of when a stage (even a composite stage) is envelope-adjoint or not, and selection of algorithms that depend on this property.

# Getting Started

## Install

```julia
julia> ]add https://github.com/jeffreyesun/HouseholdStages.jl
julia> using HouseholdStages
```

Dependencies: `ForwardDiff` (for `lift_jacobian`), `Adapt` (for
`to_device`), `NNlib`, and `SpecialFunctions`, plus stdlib
`LinearAlgebra` and `Random`. `CUDA` is required to use the GPU implementations. Julia 1.12 or later.

## Worked example — Aiyagari steady state

A three-stage chain (income shock, wealth receipt, consumption-savings
argmax) with the moment `K_supplied = ∫ wealth dΛ` attached, solved by
damped tatonnement on aggregate capital `K`.

```julia
using HouseholdStages

@kwdef struct AiyagariParams
    β :: Float64 = 0.96; σ :: Float64 = 1.5
    α :: Float64 = 0.36; δ :: Float64 = 0.08; L :: Float64 = 1.0
    y_grid :: Vector{Float64} = [0.6, 1.0, 1.4]
    P_y    :: Matrix{Float64} = [0.7 0.2 0.1;
                                 0.2 0.6 0.2;
                                 0.1 0.2 0.7]
    N_w :: Int = 400; w_max :: Float64 = 100.0
end
Base.Broadcast.broadcastable(p::AiyagariParams) = Ref(p)

function aiyagari_household(p = AiyagariParams())
    layout = GriddedLayout(
        :wealth => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :income => Discrete(p.y_grid),
    )

    shock   = MarkovStage(layout; axis = :income, transition_matrix = p.P_y)
    receipt = WealthChangeStage(layout;
        wealth_post = (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income,
        axis        = :wealth,
    )
    savings = ConsumptionSavingsStage(layout;
        β       = p.β,
        utility = (; c) -> u_crra(c, p.σ),
    )

    hh = shock ∘ receipt ∘ savings
    return with_moments(hh;
        K_supplied = at_end(:wealth),
    )
end

function aiyagari_prices(K, p = AiyagariParams())
    r = p.α * (K / p.L)^(p.α - 1) - p.δ
    w = (1 - p.α) * (K / p.L)^p.α
    return (; r, w)
end

function aiyagari_steady_state(; K_init = 5.0, update_speed = 0.05,
                                 rtol = 2e-2, max_iter = 500)
    p  = AiyagariParams()
    hh = aiyagari_household(p)
    K, V, Λ, err = K_init, nothing, nothing, Inf
    for iter in 1:max_iter
        env = (; K, aiyagari_prices(K, p)...)
        res = isnothing(V) ?
            solve_steady_state_given_env!(hh, env) :
            solve_steady_state_given_env!(hh, env; V_init = V, Λ_init = Λ)
        V, Λ = res.V, res.Λ
        K_sup = res.moments.K_supplied
        err   = abs(K_sup - K) / K
        err <= rtol && break
        K += update_speed * (K_sup - K)
    end
    return (; K, aiyagari_prices(K)..., V, Λ, err)
end
```

`aiyagari_steady_state()` returns `K = 5.679`, `r = 3.85%`, `w = 1.20`
in 18 outer iterations.

See the folder [examples/aiyagari/](examples/aiyagari/) for the full implementation, or [examples/notebooks/aiyagari.jl](examples/notebooks/aiyagari.jl) for a
commented walkthrough.

## Further Examples

For many, many further examples, please see the [examples/](examples/) folder and the overview document [EXAMPLES.md](EXAMPLES.md).

The majority of these examples are produced by LLMs given instructions for how to use the stage machinery. Internal correctness is enforced by the stage algebra and type system, but the examples have not been fully checked to faithfully implement the models in the papers they reference. They are merely illustrative and not intended as sources of truth or reference implementations of the papers they cite.

# Mathematical Framework

This package implements "stages" as *segmented, reward-tagged, mean-field Markov kernels*. The full set of stages that are prepackaged with HouseholdStages.jl are listed in [STAGES.md](STAGES.md). A more comprehensive description of this mathematical object is provided in ["Household Stages" (Sun 2026)](https://www.jeffreyesun.com/household_stages.pdf).

The backward operator can be viewed as the Bellman Operator, and the forward operator is sometimes called the Chapman-Kolmogorov operator. The stage as a whole is a "block" in the sense of [Auclert, Bardóczy, Rognlie and Straub (2021)](https://onlinelibrary.wiley.com/doi/abs/10.3982/ECTA17434).

Each stage constructs an operator $K$ and a reward $r$ as a function of $V^\text{end}$ and mean-field data `env`, i.e. $K(V^\text{end},$ `env`$)$ and $r(V^\text{end},$ `env`$)$. The backward operator applies this $K$ and $r$ to $V^\text{end}$ to obtain (dropping the dependencies of $K$ and $r$ for compactness),
$$
  V^\text{start} = r + KV^\text{end}.
$$
The forward operator applies $K'$ to $\Lambda^\text{start}$ to obtain,
$$
\Lambda^\text{end} = K'\Lambda^\text{start}.
$$
That is, $K$ and $K'$ operate on the entire value function and population distribution, respectively, as vectors over the household state space. This is the general shape of almost all stages in common use in heterogeneous-agent models. Note, however, that when the household state distribution has multiple dimensions (e.g. wealth, age, location, and sector), it is often infeasible to literally store $K$ as a large dense matrix, and this package therefore uses a variety of stage-specific sparse methods for storing $K$.

This gives the simple duality identity (for every stage not containing `PointwiseScaleStage`, such as those with discounting or reproduction),
```text
⟨V_start, Λ_start⟩ = ⟨V_end, Λ_end⟩ + ⟨r, Λ_start⟩.
```
# Building and Using Stages

A household block is implemented by first defining its **layout**, the household state space grid. Individual **stages** can then be defined on those layouts, and **composed** either temporally or parallelly. **Moments**, both aggregate and idiosyncratic, can be defined on stages. Dependence on **mean-field** variables such as prices and parameters can be implemented by defining stage parameters as functions of a mean-field container `env`. Dependence on idiosyncratic state can be implemented similarly. The household block can then be solved *given* `V_end`, `Λ_start`, and `env`, or in **steady-state** given only `env`, or as a transition path given a path of `env`s. **Sequence-space Jacobians** can also be computed automatically.

- [Layouts](#layouts)
  - [Layout consistency rules](#layout-consistency-rules)
- [Stages](#stages)
  - [Stage example: exogenous transition](#stage-example-exogenous-transition)
  - [Stage examples: discrete choice](#stage-examples-discrete-choice)
  - [Stage examples: wealth dynamics](#stage-examples-wealth-dynamics)
  - [Stage examples: structural helpers and scaffolding](#stage-examples-structural-helpers-and-scaffolding)
- [Compositors: temporal `∘` and parallel `⊕`](#compositors-temporal--and-parallel-)
- [Moments and stored policies](#moments-and-stored-policies)
- [Dependencies on mean-field and idiosyncratic state](#dependencies-on-mean-field-and-idiosyncratic-state)
  - [Sources](#sources)
  - [Anonymous function syntax](#anonymous-function-syntax)
- [Partial-Equilibrium Solvers](#partial-equilibrium-solvers)
  - [Steady State](#steady-state)
  - [Transition Path](#transition-path)
- [Sequence-Space Utilities (Fake-News Algorithm)](#sequence-space-utilities-fake-news-algorithm)

## Layouts

A **layout** is the household state space, which in this package takes the form of a vector of labelled and typed axes.

```julia
layout = GriddedLayout(
    :wealth => GriddedContinuous(0.0, 100.0, 400; spacing = :log),   # a continuous state, on a grid
    :income => Discrete([0.6, 1.0, 1.4]),                            # a discrete state, by its values
)
```

This layout is then used by every array over the state space (`V`, `Λ`, policies) produced or expected by the package. That is, the axes of each input and output array correspond to an axis of the layout. In the Aiyagari example above, `V[iw, iy]` is the value at the `iw`-th wealth node and the
`iy`-th income level.

Some stages have start and end layouts that differ, like `WealthChangeStage`. They take a separate start and end layout. (And, under the hood, start and end layouts are always stored separately.) This is subject to the following consistency rule:

### Layout consistency rules

1. The start and end layouts of a single stage, and the layouts of all stages composed via the `∘` or `⊕` combinators, must have the same axis labels in the same order.
2. If two stages are composed via `∘`, the end layout of the first stage must exactly equal the start layout of the second stage, in label and levels.
3. If two stages are composed via `⊕`, their layouts must match exactly (in label and levels) in every axis but the axis along which the two stages are combined.
4. The start and end layout of a single stage must match exactly, in label and levels, in every axis with the possible exception of the axis the stage operates along. (e.g. it is allowed for a population with three possible employment states at start-of-stage to have two possible employment states at end-of-stage, if the stage is a choice or transition over employment states.)

The layout constructor also takes an optional precision argument in the first position, `GriddedLayout(Float32, :wealth => …)` which sets the precision of the *entire model* to that level. The default is `Float64`, but note that GPU kernels are typically much faster in `Float32`.

## Stages

A stage is a Julia struct. The library also provides two ways of defining custom stages. The first --- necessary when the stage implements a custom algorithm for each fibre of the household state space --- is through explicitly defining the stage spec, its per-call kernel (the runtime data of the K-operator), and any custom policy fields which are computed and cached on the backward pass. A stage defined in this way is a "primitive stage", and examples of primitive stages can be found in [src/stages/primitive/](src/stages/primitive/). The second --- when the stage is simply a wrapper around a primitive stage or composition thereof --- is simpler. A stage defined in this way is a "derived stage", and examples of derived stages can be found in [src/stages/derived/](src/stages/derived/). A full catalogue of stages provided with the package is provided in [STAGES.md](STAGES.md).

The following sub-sections describe some common stage types, some primitive and some derived.

### Stage example: exogenous transition

- **`MarkovStage(layout; axis, transition_matrix)`** — An exogenous Markov transition along an axis. The transition kernel K is the transition matrix itself (`transition_matrix[dest, origin]`).

### Stage examples: discrete choice

- **`ArgmaxStage(layout; reward, axis)`** — hard choice along an
  `axis`. Each origin cell takes the destination maximising
  `reward[dest, origin] + V_end[dest]`. `reward` is a matrix `source`: a `Matrix`, a `FromEnv`, or a `(; dep…[, env]) -> Matrix` closure. (Sources are described below.)
  The transition kernel K is implemented as a sparse scatter.
- **`LogitChoiceStage(layout; axis, cost_matrix, ε)`** —
  a Gumbel/Fréchet/Logit/Softmax-smoothed choice over a choice axis, with transition costs/rewards defined at the origin-destination pair level:
  `cost_matrix[dest, origin]`. K is a stochastic kernel, an action
  probability tensor. For transitions in which the payoff depends only on the destination, it is more efficient to compose the `LogitChoiceStage` with a `UtilityStage` instead of baking the reward into the cost matrix. The derived stage
  `LogitUtilityStage` does this in a pre-packaged way. `MigrationStage` is sugar for `LogitChoiceStage`.

### Stage examples: wealth dynamics

The following stages are derived stages (wrappers) over more general primitive stages that can handle general continuous idiosyncratic state variables, not only wealth.

- **`WealthChangeStage(layout; wealth_post, axis = :wealth)`** —
  a deterministic wealth update, such as collection of income or interest. `wealth_post` is an anonymous function (or closure) which may take layout
  axis names as keyword arguments, as well as mean-field variables through `env`
  (`(; wealth, income, env) -> …`). **`AssetPriceChangeStage(layout; holdings_axis, ...)`** is sugar for this when the `wealth` axis represents portfolio value and a particular asset's price is changing in the stage:
  `b_post = b_pre + (env.q − env.q_last) · holdings`.
- **`ConsumptionSavingsStage(layout; β, utility, axis = :wealth, skip_monotonicity_check = false)`** —
  pick next-period wealth `b_end`. The reward is given as a function of consumption expenditure `c` implicitly defined as `c = b_in − b_end`,
  with `c ≤ 0` masked out. `utility` is `(; c, ax…[, env])`.
- **`BorrowingConstraintStage(layout; infeasible)`** — assign `-Inf` utility to cells that are "not allowed", such as states which a collateral requirement disallows.

### Stage examples: structural helpers and scaffolding

- **`UtilityStage(layout; utility)`** — a stage in which households receive additive flow utility. K is the identity on measures and the backward operator is a vector addition.
- **`IdentityStage(layout)`** — no-op (K = I). Useful as a component
  inside `product` when only one branch undergoes a nontrivial stage and an operand is needed for the other branch. The identity element of the `∘` compositor.
- **`ForgetfulSumStage(layout; axis)`** — collapse one axis of the
  state space. Effectively combines all the sub-groups defined along that axis into one.

## Compositors: temporal `∘` and parallel `⊕`

Compositors combine stages together into composite stages.

```julia
chain = s1 ∘ s2 ∘ s3                                  # time-ordered
prod  = s1 ⊕ s2                                       # parallel
cohort_chain = replicate_across(chain, :age, N)        # N uniform copies
```

- `∘` is the *temporal* composition: `s1 ∘ s2` is a `ChainStage` in which `s2` happens *after* `s1`.
- `⊕` is the *parallel* composition: `s1 ⊕ s2` is a `ProductStage`. The group axis (default label `:group`) must already exist in the layout of the component stages. The new composite stage applies `s1` to one level and `s2` to the other. The resulting K-operator is thus the block-diagonal direct sum of the components' K-operators.
- `replicate_across(stage, axis, n)` is sugar for copying a stage `n` times and applying `⊕` across the copies.

`ChainStage` and `ProductStage` are named to emphasize that they are themselves stages: the category `Stage` is closed under
`∘` and `⊕`.

## Moments and stored policies

"Moments" are defined as in Equation 12 of [Auclert, Bardóczy, Rognlie and Straub (2021)](https://onlinelibrary.wiley.com/doi/abs/10.3982/ECTA17434). Translating their notation slightly to be consistent with this document,
$$
  Y_t = \int_{x\in X^\text{end}}y(V^\text{end}(x), x)d\Lambda^\text{end}(x).
$$
That is, a moment is an integral over the household state space $X$. In this package, these can be **attached** to stages via `with_moments`.

```julia
chain = s1 ∘ s2 ∘ with_moments(savings;
    net_saving_per_household = policy((; wealth, wealth_next) -> wealth_next - wealth),
)
hh = with_moments(chain;
    K_start = at_start(:wealth),
    L_supplied = at_end((; z, env) -> z*env.w),
)
backward!(hh, V_end, env)
forward!(hh, Λ)
compute_moments!(hh, Λ, env)
m = moments(hh)                   # m.K_start, m.L_supplied
```

The moment is defined by defining its integrand, using either an axis label `Symbol` or an anonymous function which takes axis labels (and/or the container `env` of mean-field data) as its keyword arguments. If `at_start` is used instead of `at_end`, the integrand is integrated over the beginning-of-stage distribution, rather than the end-of-stage distribution.

A moment can be attached to a stage before the stage is included in a chain or product, and the moment will still be exposed as a moment of the composite stage. The distribution over which the moment is evaluated will remain the one originally specified. That is, if a moment is attached to a stage in the middle of a chain, it will be evaluated over an intermediate distribution that exists only partway through the overall `ChainStage`.

In addition to moments, which are integrals, one can also retain a **policy** (also called `integrand`), which is not integrated and is instead kept as the full grid. For instance, one can store *aggregate demand*, which is the weighted sum across the population of all household-level choices; but one can also store the full grid of individual quantities demanded for each household grid cell.

Moments and policies can be retrieved as follows:
```julia
hh  = aiyagari_household()
env = (; K = 5.679, aiyagari_prices(5.679)...)
res = solve_steady_state_given_env!(hh, env)
Λ = res.Λ
forward!(hh, Λ)
compute_moments!(hh, Λ, env)
moments(hh).K_supplied
```

## Dependencies on mean-field and idiosyncratic state

Dependencies on mean-field variables (such as prices, parameters, market tightnesses, etc.) appear in both the definitions of moments (described above) and the definitions of stages themselves (described below). They use a common syntax for expressing these dependencies through **anonymous functions** whose dependencies are encoded in the **keyword arguments** they declare.

### Sources

A **source** is a way to define stage parameters, which may be scalar-, vector-, or matrix-valued, in a way that may (or may not) depend on mean-field variables or idiosyncratic state.

For example, if transition probabilities are to depend on market tightnesses or if choices are to
depend on prices. The general solution is to allow parameters to all take values as "sources" rather
than hardcoded values. A source for a stage parameter can be any of the following:

- When there are no relevant dependencies: a fixed scalar array, such as a `Float64` or a `Matrix`.
- When there is only a dependence on `env`: a wrapper `FromEnv(:key)`, which reads `env.key` each time the stage is solved. (For example, `FromEnv(:p)` would read the value `p` from the mean-field container `env`.)
- When there is more complex dependence on `env` and/or idiosyncratic state: an anonymous function ("closure") of axes and `env`, as described below. (e.g. if job-finding rates are to depend on race, gender, location, or sector.)

### Anonymous function syntax

Functions intended to be applied at the household level are provided by the user as anonymous functions ("closures") with keyword arguments, such as,

```(; wealth, income, env) -> (1 + env.r) * wealth + env.w * income```.

A syntax for the names of the keyword arguments is used to express what a function depends on. Keyword argument names may be:

- an **axis name** (`wealth`, `income`): the cell's *value* along that axis.
- **`cell`** (in moments and policies declared with `at_start`): a container whose components are:
  - `cell.<axis>`: the *index* of the cell along that axis
  - `cell.<name>`: the value of `name` at that cell, where `name` is `V_end` or an array the stage stores, such as `destinations`.
- **`env`**: a container whose components `env.<name>` are the mean-field data (prices, aggregates, parameters, etc.).
- `before` and `after`: the value at the origin and destination of the axis that is transitioned or chosen along in a stage. (e.g. in the `reward` function of `ArgmaxStage`.)
- **`<axis>_next`**: the *destination* value which a household at each cell will end up in at the end of the stage, for a deterministic stage. (e.g. `wealth_next`, the
  post-saving wealth chosen by the household.) These are currently only supported for closures defining moments and stored policies, and are computed at the end of the specific kernel rather than at the end of the whole composite stage.
- custom names added by specific stages: e.g. `c` for consumption in `ConsumptionSavingsStage`.

Performance note: If you supply `env` to a closure, the values of the function will be recomputed whenever `env` changes. If the function does not depend on `env`, it can greatly improve performance not to include `env` in the keyword arguments.

## Partial-Equilibrium Solvers

It is often useful to ask, given a certain set of prices and parameters (provided in `env`), if the households take these prices and parameters as given, what the resulting steady state or transition path is. Typically, this is paired with an outer loop that iterates over these prices (to find general equilibrium) or parameters (to calibrate the model). Implementing that outer loop is deliberately outside of the scope of this package.

### Steady State

In steady state, there are three kinds of solvers.

- Given `env`, solve for the steady state $V$: `solve_vfi_steady_state_given_env!(hh, env)`
- Given `env` and a particular $V^{\text{end}}$, solve for the steady state $\Lambda$: first call `backward!(hh, V_end, env)` to set the policies within `hh`, then `solve_lambda_steady_state_given_env!(hh)`.
- Given `env`, solve for the steady state $V$ and $\Lambda$: `solve_steady_state_given_env!(hh, env)`.

Note however, that it is also possible, and often faster, to iterate on the value function, the
distribution and the prices together, in a single loop with no nesting: one `backward!` and one
`forward!` per iteration, and a small step on the prices. For the Aiyagari example above:

```julia
function aiyagari_single_loop(p = AiyagariParams(); K = 5.0, update_speed = 0.002,
                              tol = 1e-6, rtol = 2e-2, max_iter = 40_000)
    hh = aiyagari_household(p)

    # initialize steady-state V and Λ guesses
    V  = zeros(layout_size(end_layout(hh)))
    Λ  = masses(uniform_distribution(start_layout(hh)))

    for iter in 1:max_iter
        # Set mean-field K and prices
        env   = (; K, aiyagari_prices(K, p)...)

        # Iterate V backward and Λ forward
        V_new = copy(backward!(hh, V, env))      # one backward (Bellman) step
        Λ_new = copy(forward!(hh, Λ))            # one forward (distribution) step, using the policies computed in `backward!`

        # Compute moments
        compute_moments!(hh, Λ, env)
        K_sup = moments(hh).K_supplied

        # Compute residuals
        V_res = maximum(abs, V_new - V)
        Λ_res = maximum(abs, Λ_new - Λ)
        K_res = abs(K_sup - K) / K

        # Check convergence and update guesses
        V, Λ  = V_new, Λ_new
        max(V_res, Λ_res) < tol && K_res < rtol && return (; K, iter, V, Λ)
        K += update_speed * (K_sup - K)
    end
    error("no convergence in $max_iter iterations")
end
```

`aiyagari_single_loop()` returns `K = 5.679` in about 2,100 iterations. Calibration residuals can be
added to the same loop beside market clearing. Two things to watch: `backward!` and `forward!` return
the stage's own buffers, so copy them before comparing iterates; and the price step must be small
relative to how fast the distribution converges. At `update_speed = 0.05` this loop cycles without
converging.

### Transition Path

For transition paths, the situation is usually similar except that the input is a *path* of prices and parameters rather than a single env. For this, the package provides a solver that takes a vector of `env` objects called `env_path`.

- `solve_transition_given_env_path!(hh, env_path; Λ_0, V_T)`.

For an MIT shock, for example, typically:
* `Λ_0` is the pre-shock steady-state population distribution.
* The parameters (but not necessarily prices) in `env_path` are identical in every period and equal to the post-shock parameters.
* `V_T` is the post-shock steady-state value function.
* The prices in `env_path` are iterated over to solve for transition dynamics.

## Sequence-Space Utilities (Fake-News Algorithm)

This package also provides utilities for computing the sequence-space Jacobian of a household block. That is, the response at time $t$ to a shock at time $s$ that is announced at time 0.

The algorithm used is the Fake-News Algorithm of Auclert-Bardóczy-Rognlie-Straub 2021. It is called via:
```julia
compute_fake_news_ssj(hh, env_ss, T; inputs, outputs, mode = :fd)
```

It solves the steady state at `env_ss`, runs the fake-news
algorithm over a `T`-period horizon,
and returns the sequence-space Jacobians `J[t, s] = ∂y_t/∂env_s` as a `Dict`. The keys of the `Dict` are `(input, output)` pairs and the values are matrices whose rows represent output dates and whose columns represent shock dates.

`mode = :fd` uses finite differences and `mode = :dual` uses forward-mode automatic differentiation.

# Further Capabilities

## Automatic Differentiation

Forward-mode automatic differentiation is supported using `Dual` datatypes, including for sequence-space Jacobians:

```julia
hh  = aiyagari_household()
env = (; K = 5.679, aiyagari_prices(5.679)...)

# sequence-space Jacobians, by forward-mode AD: J[(:r, :K_supplied)] is a 50×50 matrix
J = compute_fake_news_ssj(hh, env, 50; inputs = [:r, :w], outputs = [:K_supplied], mode = :dual)

# steady-state derivatives, by finite differences
g = compute_steady_state_gradient(hh, env; inputs = [:r], outputs = [:K_supplied])
```

`compute_steady_state_gradient` differentiates by finite differences only, re-solving the steady state at `env ± h`.

At a lower level, this can be done with
```julia
lift_jacobian(stage; n_dual, tag, primal_eltype)
```

Stages also support reverse-mode AD, through
`backward_adjoint!` and `forward_adjoint!`. There is not yet a user-friendly public API for reverse-mode AD.

## Running on GPU

Loading `CUDA` loads the GPU extension. Move a built block to the device, solve it there with the
same steady-state solver, and bring it back:

```julia
using CUDA
hh_gpu = to_device(hh, CuArray)
res    = solve_steady_state_given_env!(hh_gpu, env)
hh     = to_host(hh_gpu)
```

## Current limitations

- **`to_device`** may not work properly when a
  stage is defined using closures which internally contain non-`isbits` data.
- **Differentiating through a `FromEnv` field** may not work properly.
- **`compute_steady_state_gradient`** currently does not support
  forward-mode AD and uses finite-differences instead.

## License

MIT.

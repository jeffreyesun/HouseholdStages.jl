# Assortative mating and household income: an illustrative model after Greenwood, Guner, Kocharkov and Santos (2014)

## Mechanism

Greenwood, Guner, Kocharkov and Santos (2014, AER P&P) compare, on Census data, the Gini of household
income under the observed matching of spouses with the Gini under random matching. The paper has no
household problem. This example is an illustrative structural model with its own primitives that
produces a stationary matching on which the same comparison is run.

A person with a fixed education level (high school, college, postgraduate) and some wealth earns a
wage set by their education. While single, each period they choose whom to marry by the partner's
education, or to stay single: a logit choice in which a type-`e` person marrying a type-`k` partner
pays a match cost `τ[e, k]` and receives a one-off assortative payoff `λ·(1 − |e − k|/2)` that is
largest for a like-educated partner. A married household pools both wages, so household income is
own wage plus partner wage, consumed per adult-equivalent (divided by √2); each period the household
saves, and a marriage ends with hazard `δ`. The marriage market is the caller's: `steady_state.jl`
writes `τ[e, k] = c + t[e, k]` with `t` antisymmetric, a transfer between the two spouses of an
`(e, k)` match, and adjusts `t` until the mass of type-`e` people married to type `k` equals the mass
of type-`k` people married to type `e`, and `c` until the married share is 0.6.

## Chain

```julia
hh = earn ∘ save ∘ dissolve ∘ choose
```

| Stage | Role |
|---|---|
| `WealthChangeStage` (`earn`) | Wealth becomes `(1 + r)·wealth` plus household income per adult-equivalent, own wage plus the partner's. |
| `ConsumptionSavingsStage` (`save`) | Consumption and next-period wealth on the wealth grid, log utility, discounted by `β`. |
| `MarkovStage` (`dissolve`, axis `:marital`) | A marriage ends with probability `δ = 0.10`; singles stay single. |
| `LogitChoiceStage` (`choose`, axis `:marital`) | A single picks a partner's education or stays single, at cost `τ[e, k]` less the assortative payoff, which falls with the gap between own and partner education; the married stay put. |

State `(wealth, edu, marital)`, with `marital ∈ {0, 1, 2, 3}`: single, or married to a partner of
education 1, 2 or 3. Education never changes, so each level keeps the third of the population the
uniform starting distribution gives it. Each spouse is tracked as an individual who receives the
couple's adult-equivalent income `(w_e + w_k)/√2` on their own wealth; the Gini counts a couple as
one household. Wages `w = [1.0, 1.5, 2.3]`, `β = 0.95`, `r = 0.03`, `ε = 1`, 60 wealth points.

## Results

The market is cleared at three strengths of the assortative preference. At `λ = 0` people still
choose partners, by the value of the partner's wage alone; this is not random matching.

| `λ` | ΣΛ | married | max \|M[e,k] − M[k,e]\| | corr(own, partner education) | Gini, cleared matching | Gini, random matching | var log income, couples | mean wealth |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 1.000000 | 0.600 | 6.0e-08 | −0.209 | 0.2473 | 0.2522 | 0.0479 | 0.616 |
| 1.5 | 1.000000 | 0.600 | 2.9e-08 | +0.287 | 0.2567 | 0.2506 | 0.0748 | 0.453 |
| 3.0 | 1.000000 | 0.600 | 1.7e-08 | +0.668 | 0.2625 | 0.2497 | 0.0959 | 0.304 |

"Random matching" keeps the singles and the education mix of the married from the cleared market and
re-pairs the married at random, the paper's counterfactual. The property checked: with an assortative
preference the cleared matching is positively sorted and its household-income Gini exceeds the
random-matching Gini, by 0.006 at `λ = 1.5` and 0.013 (about 5 percent) at `λ = 3`; with none, sorting
is negative and the cleared Gini lies below the random one. A partner's wage is worth more in utility
to a low-wage person, so under concave utility the low-educated bid hardest for high-educated
partners, and the cleared transfers make the lower-educated spouse pay: at `λ = 0`,
`τ = [4.73 5.98 7.63; 3.48 4.73 6.34; 1.83 3.11 4.73]` (rows own education, columns partner's). The
match matrix is symmetric to 1e-7 at every `λ`, so the market clears pair by pair. Each market clears
in about 120 tâtonnement steps; the whole run takes about 50 seconds.

## Relative to the paper

The paper measures matching in data; here the matching is the equilibrium of an invented model, so
the size of the Gini gap says nothing about the paper's estimate. With three education levels of
equal size, a 2.3-to-1 wage range, no labour-supply choice and no wage risk, the gap is small. One
symmetric population stands for both sexes. Each spouse holds individual wealth and receives the
couple's adult-equivalent income, while the Gini is of raw household income.
The interest rate is fixed and the married share is a target rather than an outcome.

```bash
julia --project=. examples/greenwood_guner_kocharkov_santos/steady_state.jl
```

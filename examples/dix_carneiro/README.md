# Dix-Carneiro (2014), "Trade Liberalization and Labor Market Dynamics"

## Mechanism

A risk-neutral worker who does not save chooses each year among non-employment and two sectors,
tradables `:T` and non-tradables `:N`, under Gumbel taste shocks of scale ν = 0.6. Workers differ in
a permanent comparative advantage θ, drawn at entry from a normal with standard deviation 0.25 on
seven points: θ/2 raises the log wage in tradables and lowers it in non-tradables. A year worked in
a sector adds a year of that sector's experience; the own-sector log-wage profile is
γ_own·e − γ_own2·e² with γ_own = 0.06 and γ_own2 = 0.0015, which peaks at 20 years, and a year in
the other sector adds only γ_cross = 0.01. Moving between the sectors costs C = 2.5, entering one
from non-employment costs C_entry = 0.5. Experience ties a worker to its sector, so a fall in the
tradables wage moves the inexperienced first and reallocates labor slowly; comparative advantage
means only the workers near the margin between the sectors move at all, so the reallocation is
partial. Workers retire at 2.5% a year and are replaced by entrants with no experience. Wages, and
the trade liberalisation that moves them, are the caller's: the driver holds them fixed and lowers
the tradables wage by 5% for good.

## Chain

```julia
switch ∘ earn ∘ gain_T ∘ gain_N ∘ discount ∘ retire ∘ enter
```

over `(θ, exp_T, exp_N, sector, exiting)`, experience `0:20` years in each sector (20 absorbs),
`sector ∈ (:home, :T, :N)`.

| Stage | Role |
|---|---|
| `SectorSwitchingStage` | Logit choice of this year's sector; costs C between sectors, C_entry from non-employment. Carries the sector-share and experience moments after the choice and the sector-by-experience mass before it. |
| `UtilityStage` | The wage `w_s·exp(±θ/2 + γ_own·own − γ_own2·own² + γ_cross·other)`, or the home value b. |
| `MarkovStage` (`:exp_T`) | Adds a year of tradables experience to those working in tradables. |
| `MarkovStage` (`:exp_N`) | Adds a year of non-tradables experience to those working in non-tradables. |
| `TimeDiscountingStage` | Discounts by β. |
| `ExogenousExit` | Retirement at rate 1 − s, valued at 0. |
| `EntryStage` | Entrants with no experience arrive in non-employment with θ drawn from its distribution, replacing the retirees. |

No stage acts on `θ`; it stays where entry puts it. The driver uses
`solve_transition_given_env_path!` for one period from a unit mass (the chance a tradables worker
stays) and for the 60-year path after the liberalisation.

## Results

```
before: ΣΛ = 1.000000   home/T/N = 0.0547 / 0.4727 / 0.4727   mean own experience T = 14.76, N = 14.76
after : ΣΛ = 1.000000   home/T/N = 0.0588 / 0.3859 / 0.5553   mean own experience T = 14.60, N = 14.94
share of tradables workers at the experience cap of 20: 0.5461

Chance a median tradables worker stays in tradables, by years of tradables experience:
  years    before    after
      0    0.8286    0.7213
      1    0.8592    0.7733
      3    0.8948    0.8430
      5    0.9134    0.8798
     10    0.9336    0.9140
     20    0.9223    0.8654

Tradables employment after the liberalisation:
  year 1 0.4571, 2 0.4480, 5 0.4292, 10 0.4102, 20 0.3912, 40 0.3846
  fall = -18.3%, half-life = 5 years

With experience capped at 10: T share 0.4576 -> 0.3776 (-17.5%), half-life = 4 years
```

A 5% cut in the tradables wage lowers tradables employment by 18.3%, from 0.4727 to 0.3859, and
the reallocation is slow: half the gap closes in 5 years, and the share is still 0.3912 after 20.
Up to ten years of experience, the chance of staying in tradables rises with tradables experience,
and the liberalisation moves the inexperienced most: a median worker with no experience leaves
with probability 0.28 after the shock, one with ten years with 0.09. At 20 years the own-sector
profile is flat while a move still lets the worker's experience grow in the other sector, so the
chance of staying dips to 0.87 after the shock.

The experience cap sits at the profile's peak, where a further year adds 0.0015 to the log wage, so
the 55% of tradables workers at the cap lose almost no wage growth to it. Capping experience at 10
years instead, below the peak, truncates the returns that tie experienced workers to their sector:
the half-life shortens from 5 to 4 years and the fall is 17.5%.

Relative to the paper: two sectors plus non-employment rather than the paper's six; no wage
shocks, education or age profile; comparative advantage as one permanent θ on seven points rather
than estimated unobserved types; perpetual-youth retirement instead of a life cycle, so experience
is capped at 20 years; and fixed wages, with a permanent 5% tradables wage fall standing in for the
liberalisation, where the paper's wages clear sectoral labor markets.

## Run

```bash
julia --project=. examples/dix_carneiro/steady_state.jl
```

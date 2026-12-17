# Chatterjee, Corbae, Nakajima and Ríos-Rull (2007) — unsecured credit priced by default risk

## Mechanism

A household with persistent income risk and occasional large expenses borrows unsecured through
one-period discount loans `a' < 0`. Each period in good standing it chooses whether to file for
bankruptcy: filing erases its debt, the period's expense included, and puts a flag on its record.
While flagged it cannot borrow (it may still save), loses a share `λ` of its income, and pays a
small utility cost `χ`; the flag is removed each period with probability `ψ`. Competitive lenders
price each loan by the borrower's own risk of filing next period,

```
q(a', y) = (1 − Σ_{y', e'} P[y, y'] π(e') d(a', y', e')) / (1 + r)   for a' < 0,
q(a', y) = 1 / (1 + r)                                                for a' ≥ 0,
```

so the budget is `c = x − q(a', y)·a'`. The schedule `q` depends on the filing decision `d`, which
depends on `q`: `steady_state.jl` solves it by damped iteration from a risk-free start. Lenders
price with the filing probability after the expense shock, as households file: a borrower entering
with `a'` and expense `e'` files at `a' − e'`, so `d(a', y', e')` is the filing stage's
`filing_choice` policy at the grid nodes the expense moves it to, weighted as the forward step
splits it there.

## Chain

```julia
expense ∘ filing ∘ reset ∘ receipt ∘ savings ∘ discount ∘ readmit ∘ shock ∘ e_shock
```

| step | exported stage | role |
|---|---|---|
| expense | `WealthChangeStage` | the period's expense shock adds to debt: `a − e` |
| filing | `DefaultStage` | good standing repays or files (→ flagged, penalty `χ`); a flagged household stays flagged |
| reset | `WealthChangeStage` | filing discharges the debt: flagged wealth is `max(a, 0)` |
| receipt | `WealthChangeStage` | loans mature at face value: `x = a + y`, or `a + (1 − λ)·y` when flagged |
| savings | `ArgmaxStage` on `:wealth` | choose `a'` on the grid with reward `u(x − q(a', y)·a')`, `q` read from `env.q`; borrowing ruled out when flagged |
| discount | `TimeDiscountingStage` | `β` on the continuation |
| readmit | `MarkovStage` on `:status` | the flag is removed with probability `ψ` |
| shock | `MarkovStage` on `:income` | five-state Rouwenhorst log-AR(1) income |
| e_shock | `MarkovStage` on `:expense` | iid expense shock `e ∈ {0, 0.45}` with probabilities `(0.98, 0.02)` |

## Results

At `β = 0.93`, `σ = 2`, `r = 0.04`, `λ = 0.10`, `χ = 0.001`, `ψ = 0.10`, log-income persistence
0.90 and standard deviation 0.30, the price schedule converges in 43 iterations
(`max|Δq| < 10⁻⁶`):

| moment | value |
|---|---|
| ΣΛ | 1.000000 |
| mean assets | +0.305 |
| share in debt | 0.485 |
| mean debt (share of mean income) | 0.188 |
| filing rate, per period among good standing | 0.82% |
| share flagged | 0.069 |

Loan price `q(a', y)` (interest rate `1/q − 1` in brackets):

| a' | y = 0.52 | y = 0.71 | y = 0.96 | y = 1.29 | y = 1.74 |
|---|---|---|---|---|---|
| −0.807 | 0.000 | 0.000 | 0.002 | 0.040 | 0.768 (30%) |
| −0.593 | 0.013 | 0.128 (681%) | 0.859 (16%) | 0.936 (7%) | 0.942 (6%) |
| −0.403 | 0.942 (6%) | 0.942 (6%) | 0.942 (6%) | 0.943 (6%) | 0.958 (4%) |
| −0.190 | 0.943 (6%) | 0.945 (6%) | 0.960 (4%) | 0.961 (4%) | 0.962 (4%) |
| −0.047 | 0.962 (4%) | 0.962 (4%) | 0.962 (4%) | 0.962 (4%) | 0.962 (4%) |

The property checked: `q` is nondecreasing in `a'` at every income and nondecreasing in income
wherever loans are funded (`q > 0.001`), so the interest rate rises with debt and with low income.
Small loans are risk-free; a middle band is priced at `0.98/(1 + r) = 0.942`, the risk of filing
after an expense shock; deeper loans are priced by income risk and become unfunded. The largest
loan with `q > 0.001` is 0.641 at the lowest income and 0.997 at the top three, and the deepest
debt any household holds is 0.569, inside what lenders fund, though the grid reaches 1.4.

## Run

```
julia --project=. examples/chatterjee_corbae_nakajima_rios_rull/steady_state.jl
```

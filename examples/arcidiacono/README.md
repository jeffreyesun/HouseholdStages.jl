# Arcidiacono (2004), "Ability Sorting and the Returns to College Major"

## Mechanism

A high-school graduate of observed math ability A chooses, in each of two college periods, a college
and a major, or enters the workforce, which is absorbing. Colleges differ in the math ability of their
students, A_j; the majors are natural science, business, social science/humanities and education.
The choice is the paper's nested logit, with schooling options in one nest and work in the other.

College pays a flow utility with a taste for the major that varies with A and A_j and an effort term
in A − A_j. The workforce pays utility in log earnings, which rise with A, A_j and college grades,
plus a taste for the major's jobs that is φ₁ times the college taste, the paper's (14)–(16). Sorting
on ability comes from both returns and tastes. The paper's finding is that tastes do most of it.

Students learn. Unobserved ability in major k is A_uk = η₁ + η₂ₖ. η₁ carries across majors and η₂ₖ
does not. First-period grades carry the signal s = G₁ − Ĝ₁ = A_uk₁ + ε_g1. Second-period utility rises
with s. A student forecasts its second-period grades, which raise its earnings, from s: through
η₁ + η₂ if it stays in its major and through η₁ alone if it switches, the paper's (4). Signal-to-noise
ratios of 0.54 for stayers and 0.45 for switchers make up the paper's §4.1. A low signal pushes a
student out of college, or into a major whose second-period utility rewards grades less (smaller ψ),
as in every move out of natural science; a high signal pushes it toward one that rewards them more,
so switchers as a whole saw better grades than stayers here.

## Chain

```julia
leave ∘ enter ∘ nest1 ∘ option1 ∘ college1 ∘ prior1 ∘ prior2 ∘ grade1 ∘ discount1 ∘
nest2 ∘ option2 ∘ belief ∘ college2 ∘ discount2 ∘ workforce          # belief = believe1 ∘ believe2
```

The chain runs over `(A, η1, η2, signal, track, choice1, choice2)`. One pass is one cohort's two college
periods. The cohort leaves at the start of the next pass, so value iteration settles at once. The
distribution leaving the block is the cohort's whole history.

| Stage | Role |
|---|---|
| `MarkovStage(:A)`, zero matrix | Last pass's cohort enters the workforce and leaves the block. |
| `EntryStage` | A cohort of unit mass over A, with its learned ability not yet drawn. |
| `LogitChoiceStage(:track)` | The outer nest, school or work, at the period's outer scale. |
| `LogitChoiceStage(:choice1)`, `(:choice2)` | A college and major within the school nest, at the nesting parameter times that scale. In period 2 it pays the cost of switching into the new major and of transferring college. A worker stays a worker. |
| `UtilityStage` (college) | The period's flow utility, or the workforce value of a student leaving for work. In period 2 it adds ψₖ·s. |
| `MarkovStage(:η1)`, `(:η2)` after the first choice | Nature draws learned ability from its prior. |
| `MarkovStage(:signal)` | The first-period grade signal, drawn from the student's true η₁ + η₂. |
| `MarkovStage(:η1)`, `(:η2)` after the second choice | The posterior p(η₁ ∣ s), then p(η₂ ∣ η₁, s). |
| `TimeDiscountingStage` | β per two-year period. |
| `UtilityStage` (workforce) | The graduate's log earnings and job taste, at the cumulative GPA its true ability gives in expectation. |

The block composes exported stages only.

### Values under beliefs, mass under the truth

The student does not know η₁ and η₂, but the block carries them as axes. Grades are drawn from them,
so mass moves under the truth, and the graduate's earnings are paid at them. No choice may read
them. So, after each choice and before the first stage that reads the hidden state, a `MarkovStage`
on each hidden axis redraws it from the student's belief given what it knows. Every column of the
matrix is that belief.

- **Backward**, the redraw takes the expectation of V under the belief. The value reaching the choice
  then depends on s alone, and the choice is the same in every cell that differs only in η.
- **Forward**, the redraw moves mass from each η to the belief. After the first choice the belief is
  the prior, so the redraw is nature drawing ability. After the grade the belief is the Bayesian
  posterior given s. The choices read only what the student knows, so the population at each s
  already holds (η₁, η₂) in that posterior's proportions, and the redraw moves no mass.
  `post_belief − pre_belief`, the joint distribution leaving and entering it, is the driver's check
  of that claim. Ability is drawn fresh inside each pass, so none from an earlier pass reaches the
  redraw, which moves no mass along a transition too; were true ability drawn from something other than
  the students' prior, the posterior redraw would overwrite it.

The prior, likelihood and posterior are one discrete model, built by `learning`. The household's
beliefs are therefore Bayes-consistent with the truth on the grid, not only in the limit. The
posterior is drawn as p(η₁ ∣ s) and then p(η₂ ∣ η₁, s), one axis per `MarkovStage`. Period-1 workers
see no grade, so their belief stays the prior.

Since beliefs are rational, the observable history (choices and signals) moves under the predictive
kernel Σ_η prior(η)·p(s ∣ η) whether or not η is carried. A chain on the signal alone, which is the
paper's own (13), gives the same choices. The hidden axes are what let the block report true ability
by outcome, as in the last table below.

## Results

```
Arcidiacono (2004): college and major choice with learning from grades
  VFI iters = 1, Λ iters = 2
  ΣΛ (the cohort)                       : 1.000000000000
  posterior redraw, max |ΔΛ| over cells  : 3.47e-18
  signal-to-noise, stay / switch         : 0.523 / 0.436  (paper: 0.54 / 0.45)
  attend college in period 1 / 2         : 0.773 / 0.521

  Mean SAT math by major (the paper's Table 11)
                      share 1   SAT 1   share 2   SAT 2
    Natural science     0.176     552     0.130     556
    Business            0.143     510     0.080     518
    Soc sci/hum         0.350     489     0.271     491
    Education           0.105     489     0.040     489
    No college          0.227     475     0.479     487

  Where each first-period major goes (the paper's Table 12), % of the major
                        NS     Bus    Soc    Edu    Drop
    Natural science   62.1%   0.8%   9.0%   0.3%  27.8%
    Business           3.8%  51.4%  15.0%   0.4%  29.4%
    Soc sci/hum        3.2%   1.0%  60.0%   0.5%  35.2%
    Education          4.8%   1.2%  22.6%  34.9%  36.5%

  First-period students by what they did next (the paper's Table 4)
                 share   mean grade surprise s   mean true learned ability η₁+η₂
    stay         0.555        +0.179                    +0.094
    switch       0.118        +0.275                    +0.144
    drop out     0.326        -0.405                    -0.212
```

The cohort's mass is one. The posterior redraw moves no mass to machine precision. The population's
own regression of true ability on the signal returns the signal-to-noise ratios the student uses.
These sit 3% below the paper's, because five nodes on ±2 sd thin the prior's tails.

Sorting follows the paper's ordering. Natural science draws the strongest math students and the
non-college the weakest. Mean ability in natural science and business rises from the first period to
the second as weaker students leave, which is the paper's "sorting before and during college". The
major constants are set so that the dropout rate of each major lands near Table 12 (data: 28%, 30%,
36% and 33%). Social science/humanities, the one cheap major to switch into, takes most of the
switchers, as in the paper. Dropouts saw low grades (s = −0.41), and the block shows that their true
learned ability is low too (−0.21). That second column is the one a block without the truth on its
grid could not report.

Two things the block does not match. Education draws students no weaker than social science's,
where the paper's are 40 points weaker: that gap leans on verbal ability, which this block leaves out.
Switchers saw higher grades than stayers, where the paper's Table 4 has students switching down with
worse grades. The likely reason is that ψₖ is applied here to every period-2 schooling option, and ψ
is larger for social science (3.05) than for business (1.95) or education (2.27), so good grades
favour the move into social science from those majors. Indexing ψ by the first-period major
instead puts switchers' grades just below stayers' (+0.18 against +0.20), but students switching
out of natural science still saw better grades than those who stayed.

Relative to the paper:

- Math ability only, at three levels. The paper finds math dominant in earnings and in choice. Verbal
  ability, class rank, sex, family income and net cost enter only through the major constants.
- Two colleges in place of each student's top three, every student admitted to both.
- One type, with the paper's one-type estimates. Its two-type mixture would add an axis known to the
  student and is not needed for the learning.
- The major constants by period are not reported, and are set by hand.
- The relative-ability square uses math alone, at the paper's coefficient on total ability.
- Table 10's "variance on the first period decision" is read as a variance: the first-period outer
  scale is its square root, and the second period's is the normalisation. The nesting parameters
  scale the inner nest.
- β is the paper's one-type yearly 1.0081, squared for a two-year period.
- Cumulative GPA is the mean of the two periods' grades. Second-period grades follow Table 6's
  regression, with A_uk in place of the forecast it was estimated on.

## Run

```bash
julia --project=. examples/arcidiacono/steady_state.jl
```

## References

- Arcidiacono (2004), "Ability Sorting and the Returns to College Major," *Journal of Econometrics*
  121(1–2), 343–375.
- Rust (1987), "Optimal Replacement of GMC Bus Engines," *Econometrica* 55(5), 999–1033.

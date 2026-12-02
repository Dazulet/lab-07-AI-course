# DECOMPOSITION — the task in named parts, before any code

**The task:** given the shop, get an ordering policy by three routes (order-up-to sweep, value
iteration, Q-learning), score all three by one rule, see what changes when one condition of the
shop changes, and recommend one route in writing.

This plan is written from the README only, before I open the notebook or `lab07_core.py`. Names of
functions and arguments below are the ones the README gives. Where the README does not give an exact
signature, I write the interface I expect, and I will follow the supplied harness if it differs.

## 1. The subproblems

I split the task into nine subproblems. Two of them (S1, S2) are supplied by the instructor and I only
use them. The backup in S4, the two Q-learning functions in S5 and the choice of the fee in S8 are mine.
The rest are runs and writing.

| # | Subproblem | What it does | Who writes it |
|---|---|---|---|
| S1 | **Shop model** | Defines the shop: states (stock in the morning), legal orders, the random demand, the daily profit, the delivery fee `K` (`order_fixed_cost`). Gives both a *simulator* (one day at a time) and a *model* (`P`, `R`). | supplied |
| S2 | **Scoring rule** | Turns any policy into one number: the exact expected discounted return from 5 units in stock, endless shop, γ = 0.95 (`score_policy`). Regret = optimum − score. | supplied |
| S3 | **Route A: order-up-to sweep** | Tries each level `S`, measures it with simulated days, keeps the best `S` and returns its policy. | supplied driver, I run it |
| S4 | **Route B: value iteration** | S4a: the Bellman backup `V → Q(s, a)`. S4b: the driver repeats it until `V` stops moving and returns the greedy policy. | S4a me, S4b supplied |
| S5 | **Route C: Q-learning** | S5a: `epsilon_greedy`, the choice of one legal order. S5b: `q_update`, one update of one entry from one observed day. S5c: the driver that runs the days with a decaying step size. | S5a, S5b me, S5c supplied |
| S6 | **Unit checks** | `check_bellman_backup` tests S4a on three small cases; `check_q_learning` tests S5a and S5b. A route is not used in any table before its check passes. | supplied, I run them |
| S7 | **Comparison under one rule** (Part 3) | Runs A, B, C on the lecture shop (`K = 0`), same γ, same ten seeds for A and C, scores every policy with S2, and reports regret, cost (env steps, backups, sec/run) and spread (mean, sd, min, max). | supplied harness, I run it |
| S8 | **Change one condition** (Part 4) | 4a: for a range of fees, how far the best order-up-to rule is from the optimum. 4b: I choose one fee `K > 0` from the 4a numbers and rerun S7 at that fee. 4c: Q-learning and the sweep get the same day budgets (1,000 to 100,000) and are compared. | choice of `K` is mine |
| S9 | **Record and justify** (Part 5 and the write-up) | The last cell writes `results.json` from the measured tables. `JUSTIFICATION.md` turns these numbers into a recommendation, with limits. | me |

**No overlap.** Each subproblem owns one thing. S1 owns the shop, S2 owns *every* score, S3/S4/S5 own
only *how a policy is found*, S6 owns correctness of my code, S7/S8 own the experiment design (which shop,
which seeds, which budgets), and S9 owns reporting. The routes never score themselves; S7 and S8 never
change a route. A route that scored itself (for example Q-learning by its own training reward) would break
the "one rule" condition, so scoring is kept in one place.

**Nothing missing.** A reader can check completeness by walking the task sentence from left to right:
"given the shop" → S1; "obtain a policy by three routes" → S3, S4, S5; "score all three by one rule" →
S2 and S7; "see what changes when one condition changes" → S8; "recommend one route in writing" → S9.
S6 is not named in the task sentence, but without it a wrong backup or update would produce wrong numbers
that look fine, so it is needed for the numbers to mean anything.

**Could the set be smaller?** Yes, in two places, and I chose not to merge:

- S6 could be folded into S4 and S5. I keep it apart because the checks run *before* any experiment and
  act as a gate: if they fail, S7 and S8 must not run. A separate step makes that gate visible.
- S7 and S8 use the same harness and could be one "experiments" step. I keep them apart because they answer
  different questions: S7 asks "which route is best on the base shop", S8 asks "does the answer depend on the
  fee and on the number of days". S8 also contains a decision (the fee `K`) that needs the output of 4a.

S4 and S5 are not merged into one "learning" step because they need different inputs (a model vs. days of
experience). That difference is exactly what the comparison is about.

## 2. Inputs, outputs and data flow

Notation: `nS` = number of stock levels (states), `nA` = number of possible orders (actions),
`legal` = boolean mask of shape `(nS, nA)`, true where an order is allowed from that stock.
A *policy* is an integer array of shape `(nS,)` with one order per state.

| # | Inputs (name: type, shape) | Outputs (name: type, shape) | When the input is wrong or the result is not usable |
|---|---|---|---|
| S1 | fee `K`: float ≥ 0 (tenge); prices and demand: fixed by the harness | simulator `step(s, a, rng) → (r: float, s_next: int)`; model `P`: float `(nS, nA, nS)`, `R`: float `(nS, nA)`; `legal`: bool `(nS, nA)` | Rows of `P` must sum to 1 for legal pairs; I trust the supplied shop and do not change it. |
| S2 | `policy`: int `(nS,)`; the shop for the same `K`; γ = 0.95; start stock 5 | `score`: float (tenge); `regret = optimum − score`: float ≥ 0 | A policy with an illegal order is rejected (error), not scored. A regret below 0 (more than tiny rounding) means a bug in S4 and stops the run. |
| S3 | shop simulator; list of levels `S`; days per level; `seed`: int | `policy`: int `(nS,)`; best `S`: int; `env_steps`: int | Each level needs some minimum of days, so with a small budget the sweep may use *more* days than asked (the README says at least 2,200). The table reports the days really used, and I compare at those. |
| S4a | `V`: float `(nS,)`; `P` `(nS, nA, nS)`; `R` `(nS, nA)`; γ: float; `legal` `(nS, nA)` | `Q`: float `(nS, nA)` with `Q[s,a] = R[s,a] + γ · Σ_s' P[s,a,s'] · V[s']` on legal pairs; illegal pairs set so they can never be chosen (for example `-inf`) | Wrong shapes → fail at once (shape error), never broadcast silently. Must not change `V` in place. |
| S4b | S4a; tolerance; max iterations | `V*`: float `(nS,)`; `policy*`: int `(nS,)` = argmax over legal `Q`; number of sweeps and backups | If `V` has not settled by the max iterations, the policy is not trusted and the run is reported as not converged. |
| S5a | `Q_row`: float `(nA,)`; `legal_row`: bool `(nA,)`; ε ∈ [0, 1]; `rng` | action `a`: int, always legal | With probability ε a uniform random legal order, otherwise the legal argmax (ties broken as the check expects). No legal action at all → error. |
| S5b | `Q`: float `(nS, nA)`; `s, a, r, s_next`; `alpha`: float (given by the driver); γ; `legal` | the same `Q` with one entry changed: `Q[s,a] += α · (r + γ · max_{legal a'} Q[s_next,a'] − Q[s,a])` | The target always looks ahead, also on day 100: the end of a 100-day episode is *truncation*, not a terminal state. The `alpha` passed in is used as is, not replaced by a constant. |
| S5c | S5a, S5b, simulator, budget of days, ε, α schedule, `seed` | `Q` `(nS, nA)`; greedy `policy` `(nS,)`; `env_steps`; `backups` | A state never visited keeps its initial `Q`; its greedy order is still legal, and the score from S2 shows the cost of that gap. |
| S6 | my S4a, S5a, S5b | pass / fail with a message | Fail → I fix the function and rerun; no later cell is trusted until it passes. |
| S7 | routes A, B, C; `K = 0`; γ = 0.95; ten seeds | table per route: score, regret, env steps, backups, sec/run; for A and C mean, sd, min, max over seeds | A seed that crashes or a missing value is shown as missing, not dropped from the mean silently. |
| S8 | 4a: list of fees; 4b: my `FIXED_COST` = `K > 0`; 4c: day budgets 1,000 … 100,000; ten seeds | 4a: regret of best order-up-to per fee; 4b: the S7 table at `K`; 4c: regret (mean, sd) per budget per route, with days really used | `K` must be > 0. If I chose a `K` where the sweep is already optimal, the comparison says nothing new, so I choose from 4a where the regret is clearly above 0. |
| S9 | all tables above | `results.json` (dict of the measured numbers, written by the notebook); `JUSTIFICATION.md` | The last cell lists anything missing; I fix that before I commit. Every number in the text is copied from a printed output. |

**Data flow (in run order):**

1. S1 builds the shop for `K = 0` → gives simulator, `P`, `R`, `legal` to S2, S3, S4, S5.
2. S6 runs the checks on S4a and S5a/S5b → gate: continue only on pass.
3. S4 (value iteration) uses `P`, `R` → `policy*` → S2 gives `optimum`. Every regret below uses this number.
4. S3 (sweep) and S5 (Q-learning) use the simulator and seeds → policies → S2 → scores → regrets.
5. S7 puts 3 and 4 into one table (Part 3).
6. S8 repeats steps 1, 3, 4 for each fee (4a), then for the chosen `K` (4b), then for each day budget (4c).
7. S9 collects S7 and S8 into `results.json` and then into `JUSTIFICATION.md`.

```
S1 shop(K) ──P,R──► S4 value iteration ──policy*──► S2 score ──optimum──┐
   │                                                                    ▼
   ├──simulator──► S3 sweep ──────policy──► S2 score ──────────► regret table (S7, S8)
   └──simulator──► S5 Q-learning ─policy──► S2 score ──────────►        │
S6 checks ──gate──► S4, S5                                              ▼
                                                     S9 results.json → JUSTIFICATION.md
```

**Can a part be built alone?** Yes for the three functions I write: S4a needs only arrays of the shapes
above and the equation; S5a needs one row of `Q`, one row of `legal`, ε and a random generator; S5b needs
`Q`, one observed day and `alpha`. None of them needs to know about seeds, tables or the fee.

## 3. Constraints, assumptions and the reason for the split

**Constraints, by subproblem:**

- S1, S2: supplied code; I do not change the shop, the drivers, the scoring or the checks. Every route is
  scored by S2 with the same γ = 0.95 and the same start stock (5).
- S3: may use the simulator only, and only the "order up to S" policy class. It cannot find a policy
  outside this class even with unlimited days.
- S4: may use `P` and `R`; uses **zero** simulated days. Its cost is in backups (model computation), not in days.
- S5: may use simulated days only; it must **not** read `P` or `R`. It may only choose legal orders. It
  must use the `alpha` the driver passes (decaying, `0.5 / (1 + n/50)`) and ε = 0.2 unless I say otherwise.
- S7, S8: the same ten seeds for every route that uses randomness, the same shop and γ within one table.
  A difference smaller than the spread over seeds is not reported as a finding.
- S9: only numbers my notebook printed; no numbers from the README.
- Environment: numpy only, no GPU, the whole notebook in about a minute.

**Assumptions, and where each one matters:**

| Assumption | Matters for |
|---|---|
| A1. The model `P`, `R` describes exactly the same shop as the simulator. | S4, and the meaning of "optimum" in S2 and all regrets |
| A2. Demand is stationary (the same every day) and independent between days. | S3, S4, S5: all three assume one fixed shop |
| A3. Discounting with γ = 0.95 in an endless shop is the right way to compare policies. | S2, S7, S8 |
| A4. Ten seeds are enough to see whether a gap is real or noise. | S7, S8, the claims in S9 |
| A5. The default ε and α schedule are reasonable; they are not tuned for each budget. | S5, S8 4c |
| A6. A manager could really collect the days a route needs. In the lab every day is simulated. | S9 (the recommendation), not the numbers |

**Why this split.** It follows *responsibility*, not the order of the notebook cells: one part makes the
shop, one part scores, one part per route finds a policy, and the experiment parts decide which shop,
seeds and budgets. This keeps the one rule in one place (S2), so a route cannot be judged by a softer
standard. It also puts the two pieces of code I write behind small, testable interfaces (S4a, S5a, S5b),
which is what the checks in S6 need.

**Alternative I considered and rejected: one subproblem per notebook Part** (Part 1, 2a, 2b, 3, 4, 5).
It is the easiest split to follow, but it mixes different jobs in one part: Part 1 holds both the shop and
the sweep route, and Part 3 and Part 4b run the same comparison twice with only the fee changed. Under that
split, the scoring rule would not be a part of its own, so nothing in the plan would force all routes to be
scored the same way, and the comparison logic would be described twice. The split by responsibility has each
job once.

**The assumption that would hurt most if wrong: A1, the model is correct.** Value iteration's policy is
optimal only for the model it is given, and every regret in every table is measured against that optimum.
If a real shop's demand differed from `P`, value iteration would still use zero days and still look perfect
in my tables, but it would be optimal for the wrong shop. The sweep and Q-learning learn from the shop
itself, so they would be hurt less. In this synthetic lab A1 holds by construction; in the written
recommendation I must say that it is the main condition under which value iteration should be chosen.

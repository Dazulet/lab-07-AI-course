# JUSTIFICATION — which route, and why

All numbers below come from my run of `lab07_three_routes.ipynb` (saved with its outputs) and are also in
`results.json`. γ = 0.95 everywhere. "Seeds" always means the ten seeds 0–9. "K" is the delivery fee in
tenge. Scores and regrets are in tenge.

## 1. What was held identical

**What I wrote and what was supplied.** I wrote three functions and made one choice:

- `bellman_backup` (cell of Part 2a): `q = R + γ · Σ_s' P[a, s, s'] · V[s']`, computed with one `einsum`
  over the *next* stock, with orders that do not fit set to `-inf`. It checks the shapes of its inputs.
- `epsilon_greedy` (Part 2b): with probability ε a uniform choice among the legal orders of that stock,
  otherwise the legal order with the highest `Q` (ties go to the smaller order, like the supplied
  `greedy_policy`).
- `q_update` (Part 2b): `Q[s,a] += α · (r + γ · max over legal a' of Q[s',a'] − Q[s,a])`, in place, with
  the `alpha` the driver passes. It always looks ahead: the end of a 100-day episode is truncation, not
  termination, so the update has no "terminal" branch.
- `FIXED_COST = 100` (Part 4b), chosen from the Part 4a table (reasons in section 3).

Everything else is supplied and unchanged: the shop, `transition_model`, the three drivers, `score_policy`,
`compare_strategies` and the checks (the first code cell is `lab07_core.py` as given).

**The checks passed.** `check_bellman_backup` printed "all three tests passed" and `check_q_learning` printed
"all tests passed", both in Part 2 and again in the last cell. What they test: for the backup, the case
`V = 0` (must give `R`), a constant `V` (must give `R + γ · 1000`, so the rows of `P` are used the right way)
and a lumpy `V` at five (stock, order) pairs, compared with a direct average over the demand. For Q-learning:
the greedy pick at ε = 0, only legal orders and a real spread at ε = 1, a greedy share of 0.8–0.93 at ε = 0.2,
and one exact update (10 → 18.7) that changes only one entry. What they do **not** test: the values on
illegal orders, the handling of the episode end (done by the driver), the decaying step size over many days,
and whether the learned policy is good. The comparison tables test that last point.

**What was the same for all three routes** (cell 3 sets `GAMMA` and `SEEDS`; cells of Part 3 and 4b call
`compare_strategies` once per shop):

- the same shop object per table (`ShopParams()` in Part 3, `ShopParams(order_fixed_cost=100)` in 4b and 4c);
- the same γ = 0.95 and the same scoring rule, `score_policy`: exact expected discounted return from 5 units
  in an endless shop. No route scores itself;
- the same seeds 0–9 for the two routes that use randomness;
- the same Q-learning settings everywhere: α = 0.5 decaying as `α / (1 + n/50)`, ε = 0.2 (the defaults; I
  did not change them).

**What was not the same.** The days each route used. Value iteration used 0 days. The sweep used 33,000 days
(30 episodes × 11 levels × 100 days) and Q-learning 100,000 days in Parts 3 and 4b. In 4c the budgets are
matched, but the sweep can only use whole episodes: at a budget of 1,000 days it used 2,200 (more than
Q-learning), at 3,000 also 2,200 (less), then 9,900, 29,700 and 99,000. Also, the same seed number does not
give the two routes the same demand stream: the driver of each route builds its own random streams from the
seed. "Same seeds" means the same ten fixed starting points, not the same days.

The notebook was run locally (Python 3.13, numpy 2.5) from top to bottom in one kernel, not in Colab.

## 2. Why each route behaves as it does

**Order-up-to sweep: Monte Carlo evaluation inside a small policy class.** It estimates each of the 11
order-up-to levels by the average return of simulated episodes and keeps the best one. Two things follow
from that principle. (1) It can only be as good as the best policy *in its class*. (2) With few episodes the
averages are noisy and it can pick the wrong level.

- On the lecture shop (K = 0) the optimum *is* an order-up-to rule: value iteration's policy is "order up to
  4 when stock <= 3", which is order-up-to-4. So the sweep should find it, and it did: all ten seeds picked
  level 4, score 8,460.2, regret 0.0, sd 0.0.
- Where it stops working: with a delivery fee the optimal policy leaves the class. At K = 100 value
  iteration's policy is "order up to 5 when stock <= 2" (wait until the shelf is low, then order a bigger
  batch, so the fee is paid less often). The best order-up-to level is still 4 and scores 6,771.2, a regret
  of 352.1 that more days cannot remove. Part 4c shows this: the sweep's regret is 352.1 with 29,700 days and
  still 352.1 with 99,000 days. With only 2 episodes per level (2,200 days) noise is added on top: mean regret
  370.9, worst seed 540.3.

**Value iteration: the Bellman optimality backup is a contraction.** Each sweep applies
`V ← max_a [R + γ P V]` to every state. This operator shrinks the distance to the true optimal values `V*`
by a factor γ = 0.95 each time, so the values converge, and the greedy policy of `V*` is optimal for the
given `P` and `R`. That is why every other route is measured against it.

- The run confirms it: it stopped after 386 sweeps (25,476 state-action backups) on the lecture shop and
  25,146 backups at K = 100, both in 0.02 s. No route scored above it in any table.
- **Why zero days of experience.** Value iteration never asks the shop what happens; it reads the answer from
  `P` (the probability of each next stock) and `R` (the expected profit). Each of its backups is an
  *expected* update: it averages over every possible demand at once. So its cost is model computation
  (backups, time), not days. The price is that someone must *know* `P` and `R`, that is, the demand
  distribution and all prices and costs. The days are not avoided; they are paid before the algorithm
  starts, by whoever estimated the demand.
- Where it stops working: (a) when the model is unknown, the route cannot start at all; (b) when the model
  is wrong (for example demand has changed), the policy is optimal for the wrong shop, and in my tables it
  would still look perfect because the same model is used for scoring; (c) when the state space is too big
  for a table (`P` has actions × states × states entries), each sweep becomes too expensive.

**Q-learning: a sampled version of the same Bellman equation (stochastic approximation).** Each day gives one
noisy sample of `r + γ max Q(s', ·)`, and the update moves one entry a step α towards it. If every legal
pair keeps being tried (ε-greedy with ε = 0.2 ensures this) and the step sizes shrink like 1/n (the schedule
`α / (1 + n/50)` does), `Q` converges to `Q*`. It is off-policy: it acts ε-greedily but learns the values of
the greedy policy, which is the one that is scored. So I expected regret to fall with days, quickly at first,
then slowly, with a large spread when days are few.

- At K = 100 (Part 4c, ten seeds) mean regret fell from 844.1 (1,000 days) to 330.4 (3,000), 136.0 (10,000)
  and 81.1 (30,000), and the sd fell from 339.8 to 64.5. Between 30,000 and 100,000 days it did not improve
  (81.1 vs 81.8, sd 64.5 vs 86.7). This fits the 1/n step size: after many visits each new day moves `Q` very
  little, and rarely visited states (high stock levels) keep wrong values for a long time.
- Unlike the sweep, Q-learning is not limited to order-up-to rules, so with the fee it can find the batch
  policy: at 100,000 days its best seed reached the optimum exactly (7,123.3), and its worst seed (regret
  296.0) was still better than the sweep (352.1).
- Where it stops working: when days are expensive. Every update is one real day; 30,000 days is about 82
  years of a real shop (30,000 / 365). It also assumes the shop does not change: with a decaying step size it
  stops adapting if demand moves.

## 3. What was measured

**Conditions.** One synthetic shop (capacity 10, price 500, unit cost 300, mean demand 2.48 units per day),
start stock 5, γ = 0.95, score = `score_policy` (exact, no noise). Seeds 0–9 for the sweep and for
Q-learning. Sweep: 30 episodes of 100 days per level (Parts 3 and 4b), `max(2, days // 1,100)` episodes in 4c.
Q-learning: 100,000 days (Parts 3 and 4b), the 4c budgets otherwise, α = 0.5 with half-life 50, ε = 0.2. Value
iteration: tolerance 1e-6 tenge. Everything except the seconds is deterministic: running the notebook again
gives the same numbers.

**Part 3: the lecture shop, K = 0, ten seeds**

| route | score mean | sd | min | max | regret mean | env steps | backups | sec/run |
|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 33,000 | 0 | 0.63 |
| value iteration | 8,460.2 | – | – | – | 0.0 | 0 | 25,476 | 0.02 |
| Q-learning | 8,421.0 | 41.5 | 8,341.5 | 8,460.2 | 39.2 | 100,000 | 100,000 | 4.02 |

**Part 4a: the best order-up-to rule against the optimum** (exact, no seeds)

| fee K | optimum | best order-up-to (level 4) | regret | value iteration's policy |
|---|---|---|---|---|
| 0 | 8,460.2 | 8,460.2 | 0.0 | order up to 4 when stock <= 3 |
| 50 | 7,670.1 | 7,615.7 | 54.3 | order up to 5 when stock <= 2 |
| 100 | 7,123.3 | 6,771.2 | 352.1 | order up to 5 when stock <= 2 |
| 200 | 6,065.5 | 5,082.2 | 983.3 | order up to 6 when stock <= 2 |
| 300 | 5,289.4 | 3,393.2 | 1,896.2 | order up to 6 when stock <= 1 |
| 400 | 4,568.7 | 1,704.2 | 2,864.5 | order up to 7 when stock <= 1 |

**Part 4b: K = 100, ten seeds**

| route | score mean | sd | min | max | regret mean | env steps | backups | sec/run |
|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 6,771.2 | 0.0 | 6,771.2 | 6,771.2 | 352.1 | 33,000 | 0 | 0.63 |
| value iteration | 7,123.3 | – | – | – | 0.0 | 0 | 25,146 | 0.02 |
| Q-learning | 7,041.5 | 86.7 | 6,827.3 | 7,123.3 | 81.8 | 100,000 | 100,000 | 4.32 |

**Part 4c: K = 100, the same budget of days, ten seeds** (regret)

| days | Q mean | Q sd | Q max | sweep episodes | sweep days used | sweep mean | sweep max |
|---|---|---|---|---|---|---|---|
| 1,000 | 844.1 | 339.8 | 1,330.3 | 2 | 2,200 | 370.9 | 540.3 |
| 3,000 | 330.4 | 286.2 | 905.5 | 2 | 2,200 | 370.9 | 540.3 |
| 10,000 | 136.0 | 152.5 | 490.8 | 9 | 9,900 | 370.9 | 540.3 |
| 30,000 | 81.1 | 64.5 | 233.2 | 27 | 29,700 | 352.1 | 352.1 |
| 100,000 | 81.8 | 86.7 | 296.0 | 90 | 99,000 | 352.1 | 352.1 |

The notebook prints that Q-learning's mean regret is below the sweep's at 3,000, 10,000, 30,000 and 100,000
days. I read it more carefully: at 3,000 days the gap (330.4 vs 370.9) is much smaller than Q-learning's sd
(286.2), so it is not a finding. From 30,000 days on it is: even the worst Q-learning seed (233.2 at 30,000,
296.0 at 100,000) is below the sweep's regret (352.1). At 1,000 days the sweep is clearly better (370.9 vs
844.1), but it used 2,200 days, more than twice the budget.

**Why K = 100.** I wanted a fee where the comparison can tell the routes apart. At K = 50 the sweep loses
only 54.3, about the same as Q-learning's spread on the lecture shop (regret 39.2, sd 41.5), so differences
there would be mostly noise. K = 100 is the smallest tested fee where the loss (352.1) is many times that
spread, and where the optimal policy changes shape (from order-up-to to "order up to 5 when stock <= 2"),
which is exactly the case that tests the sweep's limited class. Higher fees make the sweep's loss bigger
(983.3 at 200, 2,864.5 at 400), so the answer becomes obvious and says little about Q-learning against the
sweep. A fee of 100 is also half of one unit's margin (200), a moderate fee for a delivery. (100 was also the
value in the template; I kept it because the 4a numbers support it, not because it was there.)

**Why regret and not the score.** The score depends on the shop: the optimum is 8,460.2 at K = 0 and 7,123.3
at K = 100, so raw scores cannot be compared across shops. Regret says how far a route is from what is
possible on *that* shop. Scores can also be negative (order-up-to-0 scores −2,221.6 on the lecture shop), so
a percentage would mean nothing.

**Why the same seeds.** With the same ten seeds for both random routes, a difference between them cannot come
from one route getting a luckier set of seeds. The spread over those ten (sd, min, max) shows how much one
run can be trusted, and a gap smaller than that spread is not treated as a result.

## 4. The choice, and what would reverse it

**Recommendation: value iteration, for a shop manager who has the shop's records.** I mean a manager of a
small shop who has kept daily sales for some time (so the distribution of daily demand can be estimated)
and knows the price, unit cost, holding cost and shortage cost and the delivery fee. That is everything
`P` and `R` need. For this manager one day of experience costs a real day of trading, and a bad policy costs
real money for that day.

- **Against Q-learning.** At K = 100 value iteration is optimal (regret 0.0) using 0 new days and 0.02 s.
  Q-learning, given 100,000 days (about 274 years of a real shop, 100,000 / 365), still lost 81.8 on average, 296.0 on its
  worst seed, and took 4.32 s per run. With a more realistic 1,000 days (about 2.7 years, 1,000 / 365) it lost 844.1 on average.
- **Against the sweep.** At K = 100 the sweep loses 352.1 whatever its budget, because the best policy is not
  an order-up-to rule. Note also that the sweep needs a *simulator*, and a simulator of this shop needs the
  same demand distribution that value iteration needs. If the manager can simulate, the manager can build
  `P` and `R`, and then value iteration is both exact and cheaper (25,146 backups, 0.02 s, against 33,000
  simulated days, 0.63 s).
- **On the lecture shop (K = 0)** the sweep ties with value iteration (both 8,460.2, regret 0.0 on all ten
  seeds), so there the choice does not matter for profit. I would still use value iteration, because it also
  tells the manager when an order-up-to rule is *not* enough (as soon as there is a fee).

**What would change the recommendation:**

1. **The demand cannot be estimated** (a new shop, a new product, no sales history) **but a simulator or
   many cheap days are available**: choose Q-learning if it can get about 30,000 days or more (regret
   81.1 at 30,000, and every seed beat the sweep). With fewer than about 3,000 days, choose the sweep (at
   1,000 days its 370.9 is better than Q-learning's 844.1); between these, my numbers do not separate them.
2. **There is no delivery fee** (or it is very small, like K = 50 with a loss of 54.3) **and the manager
   wants a simple rule staff can follow**: the order-up-to sweep is as good as optimal and easy to explain.
3. **The model is doubtful or demand is changing** (a new competitor, seasons): value iteration's advantage
   is only as good as `P`. Then a learner that keeps learning from new days (Q-learning, probably with a step
   size that does not decay to zero) or re-estimating `P` often is safer.
4. **The shop is much bigger** (many products, so the state space grows very fast): a full table and full
   sweeps stop being practical, and sample-based methods with approximation become necessary.

Time is not a deciding factor here: every route ran in seconds (value iteration 0.02 s, sweep 0.63 s,
Q-learning about 4 s per run on my machine).

## 5. What this comparison cannot settle

- **One synthetic shop.** One demand distribution, one capacity, two fees in the full comparison (0 and 100)
  and six fees in 4a (for value iteration and the best order-up-to rule only). The ranking may not hold for
  other shops, for example one with much more variable demand.
- **Ten seeds.** Enough to see the large gaps (the sweep's 352.1 against Q-learning's 81.8 with every seed
  better), not the small ones. Differences smaller than the spread are not findings: Q-learning against the
  sweep at 3,000 days (330.4 vs 370.9, sd 286.2), and Q-learning at 30,000 against 100,000 days (81.1 vs 81.8).
  Also the sd of ten runs is itself uncertain.
- **Learner settings were not varied.** I used the given α = 0.5, half-life 50, ε = 0.2 for every budget.
  Another ε or step-size schedule could change Q-learning's numbers, especially at small budgets, so my claim
  is "Q-learning with these settings", not "Q-learning".
- **Value iteration was given the true model.** In practice `P` would be estimated from a limited number of
  days and would have errors. My tables do not show what value iteration loses with an estimated model, so the
  claim in section 4 rests on assumption A1 of my decomposition (the model is right).
- **Seconds** are wall-clock times of one machine with Python loops, not a fair measure of the algorithms'
  cost; I use them only to say that time does not decide anything here.

**What I would run next:** (1) the fair test for a real manager: estimate `P` from N days of simulated sales,
run value iteration on that estimate, and compare it with Q-learning given the same N days; (2) 30 or more
seeds to narrow the spread; (3) a small grid of ε and half-life per budget; (4) demand that changes over time.
Until (1) is done, the recommendation in section 4 is strongest for a manager whose demand records are long
and stable, and weaker for one with only a few months of data.

## 6. AI-use declaration

I used two AI tools in this assignment.

- **ChatGPT** helped me plan the work and write the prompt (the list of stages, checks and rules) that I
  gave to Claude Code.
- **Claude Code** (Anthropic, model Claude Opus 5.5) did the programming and the experiments under that
  prompt: it cloned my fork, wrote `DECOMPOSITION.md` from the README before the notebook was opened and
  committed it first, wrote `bellman_backup`, `epsilon_greedy` and `q_update`, ran the notebook locally from
  top to bottom (which also wrote `results.json`), chose `FIXED_COST = 100` from the Part 4a table, analysed
  the outputs and drafted this document.

No AI tool produced any number in this document: every number was printed by the notebook run saved in this
repository and is also in `results.json`. The supplied shop, drivers, scoring rule and checks were not
changed.

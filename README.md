# 0/1 Knapsack Blitz — v4

![Knapsack Blitz v4](docs/intro.png)

[![0/1 Knapsack Blitz](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/champeil/knapsack-blitz-v3/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/champeil/knapsack-blitz-v3/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact 0/1 knapsack batch solver: read a batch of cases, answer each with the
largest total value of a set of items whose total weight is at most the
capacity, as fast as possible.

v3 was our entry for make.fun's *0/1 Knapsack Blitz: Fastest Solver Wins*
(rank 324/5898 in the final; badges above are that entry's). v4 is a
post-competition improvement for reuse, built by studying the winners'
published techniques (their source is withheld; only titles are public).
The top entries all used **integer Lagrangian fixing / reduction**, which v3
lacked. v4 adds it, plus a dispatch tweak for the small cores it produces.
Locally v4 is 6.8× faster than v3 on the dev examples and faster on every
simulated hidden shape (15× on small-value N=500, 73× on correlated
N=150/W=8000, 5–6× on practice/w4000 shapes; unchanged on tiny/MITM-correlated
shapes where fixing provably cannot shrink the problem).

## How it works

`main.py` (Python 3.13, standard library only) reads the batch from
`/input/<id>.in` and writes one answer per line to `/output/<id>.out`.
One `read()`, one `map(int, data.split())`, one `write()`, then `os._exit(0)`.

Per case (n = usable items, weight at most W and value above 0; TW = their
total weight; TV = their total value), it dispatches to the cheapest exact
method:

- n == 0 or W == 0 → 0. TW ≤ W → TV (every usable item fits). Totals use
  C-level `sum`/`max`, so the 3× 15,000-item all-fit cases cost ~1.8 ms.
- n ≤ 12 → classic meet-in-the-middle (2**(n/2) subsets are cheaper than
  computing totals for the all-fit shortcut).
- **n > 20 → Lagrangian / reduced-cost fixing.** Sort by efficiency ratio
  v/w (float key, verified exactly by adjacent cross-multiplication, with a
  `Fraction`-sort fallback — no float ever decides anything). The LP
  relaxation's break item gives shadow price λ = v_b/w_b and bound U; a
  greedy ratio-order fill plus the best single item give a feasible lower
  bound L. Flipping item i from its LP value drops the LP bound by at
  least |v_i − λ·w_i|, so when |v_i·w_b − v_b·w_i| ≥ (U−L)·w_b (pure
  integer test) every solution flipping i is worth at most L, and i is
  fixed to its LP value: fixed-in value/capacity are banked, fixed-out
  items dropped. Only the small "core" near the break ratio is solved
  exactly, and the answer is max(L, banked + core optimum) — provably
  exact. Typical core: ~12 of 100 items on the practice shape, 25 of 150
  on the correlated shape. A second fixing round runs after a big shrink;
  on near-perfect correlation nothing fixes and dispatch proceeds as in v3.
- 13 ≤ n ≤ 30 → meet-in-the-middle with Pareto-pruned halves (each half's
  subset frontier is pruned with C-level sort/`accumulate`, then combined
  with `bisect`); classic MITM below n = 16 and as a fallback if a
  half-frontier explodes. When n·W·B is small (typical Lagrangian core:
  few items, small remaining capacity) SWAR capacity DP beats both —
  measured crossover n·W·B ≈ 600k.
- W ≤ 200 → grouped capacity DP (prefix sums per weight class).
- n·W ≤ 2,000,000 → SWAR capacity DP or Pareto frontier, picked by a
  sample probe: SWAR's cost is predictable from W and the lane width, so
  the first 20 items are run through the Pareto merge and the frontier
  size is extrapolated; the probe's frontier is reused if Pareto wins.
  SWAR itself is ~13 C-level bigint ops per item: the DP row is one Python
  bigint, one lane per capacity, lane width B minimal for TV
  (B = TV.bit_length() + 2, so no lane ever touches its guard bit), with
  `T = (P + v*ONES) << wB` and a guard-bit lane-wise max.
- n·TV ≤ 2,000,000 → SWAR value DP (min weight per value lane, B minimal
  for W); the answer is read with one parallel lane compare plus
  `bit_length`, no per-lane Python scan.
- Defensive Pareto fallback (unreachable under the competition's four
  bounds; Lagrangian fixing also rescues beyond-bounds shapes — a
  5,000-item W=4000 case drops from 2.1 s to 4.4 ms).

Winner techniques measured and not adopted: lazily compiled per-shape
solvers (exec-generated code; the core dispatch above already captures the
win without the correctness risk) and chunked float-sum parsing
(`map(int, data.split())` measured fastest among stdlib options).

## Verification

- Differential tests: 1,429 cases, 0 mismatches — 400 small vs brute force,
  150 medium vs a plain reference capacity DP, 80 small-value vs a
  reference value DP, 60 duplicate-weight, 60 duplicate-value, 60
  correlated, 60 MITM-shape, 60 equal-ratio (λ ties everywhere), 60
  near-equal-ratio (tight gap), 60 two-ratio-cluster, 100 practice-shape
  vs v3, 60 huge weight/value vs v3, 40 small-W many-items, 80
  capacity-fraction sweep, 80 n=16–30 small-W, 19 hand-made edges.
- End-to-end: dev examples match reference outputs; a 25-case mixed-shape
  batch matches v3 exactly, run as a separate process via the
  `MAKEFUN_INPUT_DIR`/`MAKEFUN_OUTPUT_DIR` contract.
- Benchmark (local, Python 3.12, solve-only, best of 7, ms): dev examples
  v3 15.90 → v4 2.35 (6.8×); hidden mimics v3 2277 → v4 109 (21×, driven
  by the beyond-bounds shape; excluding it, v3 171 → v4 104 with
  MITM-correlated's unchanged 75 ms dominating both). Per shape:
  1,500 tiny 7.98 → 7.90; practice-20 16.09 → 2.74; MITM 1.75 → 0.45;
  MITM-correlated 76.56 → 75.40; N=500 values 1–4 (×2) 26.48 → 1.78;
  correlated N=150 W=8000 8.84 → 0.12; N=20,000 W=60 7.86 → 7.80;
  N=20,000 W=4000 (250 usable) 7.26 → 1.42; 3× all-fit 1.83 → 1.84;
  f05-mix (40 cases) 9.37 → 2.87; W=100 N=500 (×5) 7.27 → 1.88;
  beyond-bounds N=5,000 W=4000 2105.93 → 4.41.

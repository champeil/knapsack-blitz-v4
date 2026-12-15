"""0/1 Knapsack Blitz v4 — Lagrangian-reduction improvement for reuse.

Reads the batch from $MAKEFUN_INPUT_DIR (default /input), writes one answer
per case to $MAKEFUN_OUTPUT_DIR (default /output). Exact solver, Python 3.13
stdlib only. Per-case dispatch (n = usable items after dropping weight > W
and value 0; TW = usable total weight; TV = usable total value):

- all-fit shortcut (C-level sums, no item list built);
- n <= 12: classic meet-in-the-middle (cheaper than computing totals);
- 13 <= n <= 30: meet-in-the-middle via Pareto-pruned halves (each half's
  subset frontier is pruned with C-level sort/accumulate, then combined
  with bisect); classic MITM below n = 16, and as a fallback if a
  half-frontier explodes (near perfectly correlated weights/values);
  SWAR capacity DP instead when n*W*B is small (typical Lagrangian core);
- n > 20: Lagrangian / reduced-cost fixing (the winners' key technique,
  absent from v3). Items are sorted by efficiency ratio v/w; the LP
  relaxation's break item gives shadow price lambda = v_b/w_b and bound
  U, a greedy fill gives lower bound L. Any item whose reduced-cost
  magnitude |v - lambda*w| reaches the gap U - L is provably fixed to
  its LP value (in or out) in every solution beating L, so it leaves the
  problem: fixed-in value/capacity are banked, fixed-out items dropped,
  and only the small "core" near the break ratio is solved exactly.
  Answer = max(L, banked + core optimum) — exact, all-integer tests.
  Typical core: ~12 of 100 items on the practice shape;
- W <= 200: grouped capacity DP (prefix sums per weight class);
- n*W <= 2,000,000: SWAR packed-bigint capacity DP or Pareto frontier,
  picked by a 20-item sample probe — the DP array is one Python bigint,
  lanes of B bits (B minimal for TV), each item update is ~13 C-level
  bigint ops (T = (P + v*ONES) << wB, guard-bit lane-wise max);
- n*TV <= 2,000,000: SWAR value DP (min-weight lanes), final answer read
  with one parallel lane compare + bit_length (no per-lane scan);
- defensive Pareto fallback (unreachable under the four bounds).
"""

import os
from bisect import bisect_right
from fractions import Fraction
from itertools import accumulate
from operator import itemgetter

# ---------------- SWAR helpers (cached per lane count) ----------------
_cache = {}

def _swar_consts(nlanes, B):
    key = (nlanes, B)
    c = _cache.get(key)
    if c is None:
        # ONES has 1 in the lowest bit of each lane:
        # (2**(n*B)-1) // (2**B - 1) = sum_{i<n} 2**(i*B).
        ONES = ((1 << (nlanes * B)) - 1) // ((1 << B) - 1)
        G = ONES << (B - 1)  # guard bit (top bit) of each lane
        ALL = (1 << (nlanes * B)) - 1
        c = (G, ALL, ONES)
        _cache[key] = c
    return c


def _swar_capdp(items, W, tv):
    """Max-value capacity DP via SWAR. Lanes hold values < 2**(B-1).

    B is minimal for tv (B = tv.bit_length() + 2): that keeps every lane
    value < 2**(B-1) and every single value v < 2**B (so v*ONES really is
    v in every lane, with no carry between lanes).
    """
    B = tv.bit_length() + 2
    if B > 64:
        B = 64
    nlanes = W + 1
    G, ALL, ONES = _swar_consts(nlanes, B)
    sh = B - 1
    P = 0
    for w, v in items:
        # T[c] = dp[c-w] + v for c >= w, 0 below (the shift zeroes them).
        T = ((P + v * ONES) << (w * B)) & ALL
        # Lane-wise max(P, T) via guard bits; the select is borrow-free.
        D = (P | G) - T
        H = D & G
        M = (H - (H >> sh)) | H
        P = T ^ ((P ^ T) & M)
    return (P >> (W * B)) & ((1 << B) - 1)


def _swar_valdp(items, tv, W):
    """Min-weight value DP via SWAR. Lanes hold weights; INF = W+1.

    B = (W+1).bit_length() + 3: lanes must hold min-weights up to W+1 and
    intermediate sums up to ~2W+2 without touching the guard bit.
    The answer is read with one parallel lane compare: the highest lane
    whose min-weight is <= W, via bit_length (no per-lane Python loop).
    """
    B = (W + 1).bit_length() + 3
    if B > 64:
        B = 64
    nlanes = tv + 1
    G, ALL, ONES = _swar_consts(nlanes, B)
    sh = B - 1
    INF = W + 1
    INFONES = INF * ONES
    P = INFONES & ~((1 << B) - 1)  # lane 0 = 0, rest INF
    for w, v in items:
        if v == 0:
            continue
        T = ((P + w * ONES) << (v * B)) & ALL
        # Lanes < v cannot be reached by taking this item: force INF.
        low = (1 << (v * B)) - 1
        T = (T & ~low) | (INFONES & low)
        # Lane-wise min(P, T) via guard bits.
        D = (T | G) - P
        H = D & G
        M = (H - (H >> sh)) | H
        P = T ^ ((P ^ T) & M)
    # Lane i is feasible iff minw[i] <= W, i.e. minw[i] < W+1. Flag the
    # lanes with minw >= W+1 (infeasible) with one parallel compare,
    # invert, and take the highest feasible lane.
    D = (P | G) - INFONES
    X = (D >> sh) & ONES
    F = ONES ^ X
    return (F.bit_length() - 1) // B


# ---------------- MITM (n <= 30) ----------------
def _mitm(items, W):
    """Classic meet-in-the-middle (v2's version)."""
    m = len(items)
    h = m >> 1
    A = [(0, 0)]
    for w, v in items[:h]:
        A += [(a + w, b + v) for a, b in A]
    B = [(0, 0)]
    for w, v in items[h:]:
        B += [(a + w, b + v) for a, b in B]
    A = [t for t in A if t[0] <= W]
    A.sort()
    aw = []
    av = []
    best = -1
    for w, v in A:
        if v > best:
            aw.append(w)
            av.append(v)
            best = v
    ans = 0
    br = bisect_right
    for w, v in B:
        if w <= W:
            i = br(aw, W - w) - 1
            if i >= 0:
                t = v + av[i]
                if t > ans:
                    ans = t
    return ans


def _half_frontier(items, W, limit):
    """Pareto frontier of one half's subsets, or None if it explodes.

    Sorted (weight, value) pairs with strictly increasing values, one
    entry per weight (the max value at that weight). The prune is
    C-level: sort + accumulate(max) + a filter. Returns None once the
    frontier passes `limit` (near-perfect weight/value correlation).
    """
    F = [(0, 0)]
    for w, v in items:
        sh = [(a + w, b + v) for a, b in F if a + w <= W]
        merged = sorted(F + sh)
        vs = [p[1] for p in merged]
        rm = list(accumulate(vs, max))
        F = [p for p, r, pr in zip(merged, rm, [-1] + rm[:-1]) if r > pr]
        out = []
        lastw = None
        for p in F:
            if p[0] == lastw:
                out[-1] = p
            else:
                out.append(p)
                lastw = p[0]
        F = out
        if len(F) > limit:
            return None
    return F


def _mitm_pareto(items, W):
    """MITM with Pareto-pruned halves; None if a half explodes."""
    m = len(items)
    h = m >> 1
    A = _half_frontier(items[:h], W, 8192)
    if A is None:
        return None
    B = _half_frontier(items[h:], W, 8192)
    if B is None:
        return None
    aw = [p[0] for p in A]
    av = [p[1] for p in A]
    ans = 0
    br = bisect_right
    for w, v in B:
        i = br(aw, W - w) - 1
        if i >= 0:
            t = v + av[i]
            if t > ans:
                ans = t
    return ans


# ---------------- Pareto frontier (general case + sample probe) ----------------
def _pareto_run(items, W, limit, fw=None, fv=None):
    """Pareto frontier merge over `items`. May start from an existing
    frontier (fw, fv) — the sample probe runs the first items, then the
    caller either continues from it or discards it. Returns
    (fw, fv, exploded)."""
    if fw is None:
        fw = [0]
        fv = [0]
    br = bisect_right
    for w, v in items:
        lim = W - w
        if lim < 0:
            continue
        lb = br(fw, lim)
        la = len(fw)
        nw = []
        nv = []
        aw = nw.append
        av = nv.append
        i = 0
        j = 0
        best = -1
        while i < la and j < lb:
            if fw[i] <= fw[j] + w:
                cw = fw[i]
                cv = fv[i]
                i += 1
            else:
                cw = fw[j] + w
                cv = fv[j] + v
                j += 1
            if cv > best:
                aw(cw)
                av(cv)
                best = cv
        while i < la:
            cw = fw[i]
            cv = fv[i]
            i += 1
            if cv > best:
                aw(cw)
                av(cv)
                best = cv
        while j < lb:
            cw = fw[j] + w
            cv = fv[j] + v
            j += 1
            if cv > best:
                aw(cw)
                av(cv)
                best = cv
        fw = nw
        fv = nv
        if len(fw) > limit:
            return fw, fv, True
    return fw, fv, False


def _pareto(items, W, limit):
    fw, fv, ex = _pareto_run(items, W, limit)
    return fv[-1], ex


# ---------------- grouped DPs (kept for shapes where SWAR is not ideal) ----------------
def _capdp_grouped(items, W):
    cls = {}
    for w, v in items:
        lst = cls.get(w)
        if lst is None:
            cls[w] = [v]
        else:
            lst.append(v)
    dp = [0] * (W + 1)
    for w, vals in cls.items():
        vals.sort(reverse=True)
        lim = W // w
        if len(vals) > lim:
            del vals[lim:]
        pref = [0]
        s = 0
        for x in vals:
            s += x
            pref.append(s)
        old = dp
        new = old[:]
        for k in range(1, len(pref)):
            shift = k * w
            pk = pref[k]
            seg = new[shift:]
            src = old[:W + 1 - shift]
            new[shift:] = [a if a > b + pk else b + pk for a, b in zip(seg, src)]
        dp = new
    return dp[W]


def _valdp_grouped(items, tv, W):
    INF = W + 1
    cls = {}
    for w, v in items:
        if v == 0:
            continue
        lst = cls.get(v)
        if lst is None:
            cls[v] = [w]
        else:
            lst.append(w)
    minw = [INF] * (tv + 1)
    minw[0] = 0
    for v, ws in cls.items():
        ws.sort()
        lim = tv // v
        if len(ws) > lim:
            del ws[lim:]
        pref = [0]
        s = 0
        for x in ws:
            s += x
            pref.append(s)
        old = minw
        new = old[:]
        for k in range(1, len(pref)):
            shift = k * v
            pk = pref[k]
            seg = new[shift:]
            src = old[:tv + 1 - shift]
            new[shift:] = [a if a < b + pk else b + pk for a, b in zip(seg, src)]
        minw = new
    t = tv
    while t > 0 and minw[t] > W:
        t -= 1
    return t


_w0 = itemgetter(0)
_v0 = itemgetter(1)

# ---------------- Lagrangian / reduced-cost fixing ----------------
def _lagrangian(items, W):
    """Reduced-cost variable fixing (winners' core technique).

    items: usable items (w <= W, v > 0) with total weight > W. Returns
    None if nothing could be fixed, (L, 0, None, 0, 0, 0) if the LP
    bound meets the lower bound L (L is optimal), else
    (L, base, core, core_W, core_tw, core_tv): banked fixed-in value,
    the unfixed core items (filtered to w <= core_W), and its capacity
    and totals. The exact answer is max(L, base + optimum(core)).

    Method: sort by efficiency ratio v/w descending (float key, verified
    exactly by adjacent cross-multiplication, Fraction-sort fallback —
    no float ever decides anything). The break item b is the first that
    overflows W; shadow price lambda = v_b/w_b, LP bound
    U = Vpre + (W - Wpre)*lambda. Greedy ratio-order fill plus the best
    single item give a feasible lower bound L. Flipping item i from its
    LP value drops the LP bound by at least |v_i - lambda*w_i| (refill
    or removal at rate lambda is the best case), so when
    |v_i*w_b - v_b*w_i| >= (U - L)*w_b every solution flipping i is
    worth at most L, and i can be fixed to its LP value. All tests are
    integer arithmetic.
    """
    s = sorted(items, key=lambda it: it[1] / it[0], reverse=True)
    for i in range(len(s) - 1):
        if s[i][1] * s[i + 1][0] < s[i + 1][1] * s[i][0]:
            s = sorted(items, key=lambda it: Fraction(it[1], it[0]),
                       reverse=True)
            break
    Wpre = 0
    Vpre = 0
    b = -1
    for i, (w, v) in enumerate(s):
        if Wpre + w > W:
            b = i
            break
        Wpre += w
        Vpre += v
    # Caller guarantees total weight > W, so the break item was found.
    wb, vb = s[b]
    cap = W
    L = 0
    best1 = 0
    for w, v in s:
        if v > best1:
            best1 = v
        if w <= cap:
            cap -= w
            L += v
    if best1 > L:
        L = best1
    gap_num = (Vpre - L) * wb + (W - Wpre) * vb  # (U - L) * wb >= 0
    if gap_num <= 0:
        return (L, 0, None, 0, 0, 0)
    base = 0
    fixed_w = 0
    core = []
    fixed_any = False
    for i, (w, v) in enumerate(s):
        if i == b:
            core.append((w, v))
            continue
        d = v * wb - vb * w
        if d >= gap_num:
            # Ratio above lambda, penalty covers the gap: must be in.
            base += v
            fixed_w += w
            fixed_any = True
        elif -d >= gap_num:
            # Ratio below lambda, penalty covers the gap: must be out.
            fixed_any = True
        else:
            core.append((w, v))
    if not fixed_any:
        return None
    core_W = W - fixed_w
    # Core items heavier than the remaining capacity can never be taken;
    # dropping them is exact and keeps the w <= W invariant the SWAR
    # solvers rely on (their shifts are sized by W).
    core = [(w, v) for w, v in core if w <= core_W]
    core_tw = sum(map(_w0, core))
    core_tv = sum(map(_v0, core))
    return (L, base, core, core_W, core_tw, core_tv)


# ---------------- dispatch ----------------
def _solve_items(items, W, tw, tv, lag=True):
    """Exact optimum for usable items (w <= W, v > 0) with totals tw/tv."""
    m = len(items)
    if m == 0 or W == 0:
        return 0
    if tw <= W:
        return tv
    # Lagrangian fixing: shrink to the core near the break ratio before
    # paying DP/MITM cost on every item. Skipped when the sort would
    # dominate (huge m into the cheap grouped DP), allowed at any m when
    # the alternative is the expensive Pareto fallback. On no-shrink
    # (near-perfect correlation) it returns None and dispatch proceeds.
    if lag and m > 20 and not (W <= 200 and m > 1000) and (
            m <= 3000 or (m * W > 2_000_000 and m * tv > 2_000_000)):
        r = _lagrangian(items, W)
        if r is not None:
            L, base, core, core_W, core_tw, core_tv = r
            if core is None:
                return L
            # A second Lagrangian round only after a big shrink;
            # otherwise dispatch the core straight to DP/MITM.
            sub = _solve_items(core, core_W, core_tw, core_tv,
                               lag=len(core) * 4 <= m * 3)
            t = base + sub
            return L if L > t else t
    if m <= 30:
        # Classic MITM wins for small m (measured crossover m ~= 16);
        # Pareto-pruned halves win big above it when W is large. For
        # small W (typical of Lagrangian cores) SWAR capacity DP beats
        # both: its cost tracks m*W*B bigint bits, MITM's tracks the
        # frontier. Measured crossover m*W*B ~= 600k.
        if m < 16:
            return _mitm(items, W)
        B = tv.bit_length() + 2
        if B > 64:
            B = 64
        if m * W * B <= 600_000:
            return _swar_capdp(items, W, tv)
        r = _mitm_pareto(items, W)
        if r is None:
            r = _mitm(items, W)
        return r
    # Small capacity: grouped capacity DP is fastest here.
    if W <= 200:
        return _capdp_grouped(items, W)
    # n*W <= 2,000,000: SWAR capacity DP or Pareto frontier — pick by a
    # sample probe. SWAR's cost is predictable from W and the lane width
    # (~13 bigint ops/item, ~0.3us + ~1.3ns/limb each); Pareto's cost
    # depends on the frontier, so probe the first 20 items and
    # extrapolate. If the probe explodes, SWAR wins outright.
    if m * W <= 2_000_000:
        # For W <= 2000 SWAR is near-always best (cheap bigint ops), so
        # skip the probe. For larger W, Pareto can win when the frontier
        # stays small, so probe the first 20 items and extrapolate.
        if W <= 2000:
            return _swar_capdp(items, W, tv)
        B = tv.bit_length() + 2
        if B > 64:
            B = 64
        swar_us = m * 13 * (0.30 + (W * B / 64) * 0.0013)
        fw, fv, ex = _pareto_run(items[:20], W, 512)
        if not ex:
            pareto_us = m * len(fw) * 1.5
            if pareto_us < swar_us:
                # Continue from the probe frontier; bail to SWAR if the
                # frontier grows far past the probe's (bad prediction).
                _, fv2, ex2 = _pareto_run(items[20:], W,
                                          max(512, 4 * len(fw)), fw, fv)
                if not ex2:
                    return fv2[-1]
        return _swar_capdp(items, W, tv)
    # n*TV <= 2,000,000: SWAR value DP.
    if m * tv <= 2_000_000:
        return _swar_valdp(items, tv, W)
    # Defensive fallback: unreachable under the four bounds (every case
    # meets n<=30, all-fit, n*W<=2M or n*TV<=2M, all handled above).
    a, ex = _pareto(items, W, max(512, W + 1))
    if not ex:
        return a
    if W <= 3_000_000:
        return _capdp_grouped(items, W)
    if tv <= 3_000_000:
        return _valdp_grouped(items, tv, W)
    a, _ = _pareto(items, W, 1 << 60)
    return a


def solve(n, W, ws, vs):
    if n == 0 or W == 0:
        return 0
    if n <= 12:
        # Tiny case: classic MITM is exact and its 2**(m/2) subsets are
        # cheaper than computing totals for the all-fit shortcut.
        items = [(w, v) for w, v in zip(ws, vs) if v and w <= W]
        if not items:
            return 0
        return _mitm(items, W)
    if max(ws) <= W:
        # Every item is usable: C-level sums, no item list needed yet.
        tw = sum(ws)
        tv = sum(vs)
        if tw <= W:
            return tv
        items = [(w, v) for w, v in zip(ws, vs) if v]
    else:
        items = [(w, v) for w, v in zip(ws, vs) if v and w <= W]
        if not items:
            return 0
        tw = sum(map(_w0, items))
        tv = sum(map(_v0, items))
    return _solve_items(items, W, tw, tv)


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for f in os.listdir(inp):
        if f.endswith(".in"):
            name = f
            break
    if name is None:
        os._exit(0)
    with open(os.path.join(inp, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    T = nums[0]
    p = 1
    ans = []
    ap = ans.append
    for _ in range(T):
        n = nums[p]
        W = nums[p + 1]
        p += 2
        end = p + n + n
        ap(str(solve(n, W, nums[p:end:2], nums[p + 1:end:2])))
        p = end
    out = "\n".join(ans) + "\n"
    with open(os.path.join(outd, name[:-3] + ".out"), "wb") as fh:
        fh.write(out.encode())
    os._exit(0)


main()

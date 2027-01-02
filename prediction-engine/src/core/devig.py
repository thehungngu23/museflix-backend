"""De-vig (remove bookmaker overround) + market blending helpers.

Stdlib only.  All functions are pure.

Why this module exists (luat Sep 01/01/2027)
--------------------------------------------
* The model must be sanity-checked against the bookmaker, never inflated
  above it without evidence ("khong thoi %", "sanity vs nha cai").
* Model probabilities are blended *towards* the de-vigged market with
  model weight ``alpha`` (lane D recalibration 01/01/2027, see
  PHASE_ALPHA).  At half-time the model has seen 45 minutes of real
  play, so alpha is kept higher.
* Quarter / integer lines can push, so EV uses (p_win, p_push, p_lose)
  stake fractions, never a bare win probability.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

# Model weight when blending towards the de-vigged market, by phase.
#
# Lane D recalibration (01/01/2027), ONE definition everywhere:
#   logit(p_cal) = alpha*logit(p_raw) + (1-alpha)*logit(p_market)
# Old alpha EARLY 0.18 came from the round-18 anecdote (max-edge picks,
# n=20, selection-biased) and made the label gates mathematically
# unreachable: at odd 1.8 (p_market~0.52) p_cal>=0.65 needed
# p_raw>=0.956, p_cal>=0.58 needed p_raw>=0.807 (lane C audit P0-2).
# Evidence for a higher alpha: lane A hybrid mu calibration on
# valid 2024/25 + test 2025/26 (2,003 matches each) -- mean predicted
# vs actual total: goals 2.745/2.721 vs 2.722/2.724 (+0.8%/-0.1%),
# corners 9.822/9.690 vs 9.724/9.748 (+1.0%/-0.6%), cards biased high
# 4.403/4.296 vs 4.211/4.180 (+4.6%/+2.8%).  The mu model is aggregate-
# calibrated, so 82% market weight double-shrinks it; but the market
# still aggregates information the model lacks, so alpha stays < 0.5
# pre-match.  With alpha EARLY 0.40: p_cal>=0.58 needs p_raw~0.67 and
# p_cal>=0.65 needs p_raw~0.81 at odd 1.8 -- reachable, still rare.
# This is NOT an ROI backtest (dataset has no odds by design); shadow
# log Brier/ECE vs market must confirm before any alpha increase.
PHASE_ALPHA = {
    "EARLY": 0.40,
    "LINEUP_CONFIRMED": 0.45,
    "IN_PLAY": 0.50,
    "HALF_TIME": 0.55,
}

ProbTriple = Tuple[float, float, float]  # (p_win, p_push, p_lose)


def implied_probs(odds: Sequence[float]) -> List[float]:
    """Raw implied probabilities 1/odds (still contain the overround)."""
    out = []
    for o in odds:
        if o is None or not math.isfinite(o) or o <= 1.0:
            raise ValueError(f"decimal odds must be > 1.0, got {o!r}")
        out.append(1.0 / o)
    return out


def overround(odds: Sequence[float]) -> float:
    """Bookmaker margin: sum(1/odds) - 1.  E.g. 0.05 == 5% overround."""
    return sum(implied_probs(odds)) - 1.0


def devig_proportional(odds: Sequence[float]) -> List[float]:
    """Basic normalisation: p_i = (1/o_i) / sum(1/o_j).

    Simple and robust; tends to understate favourites slightly because
    bookmakers load more margin onto longshots (favourite-longshot bias).
    """
    raw = implied_probs(odds)
    s = sum(raw)
    return [p / s for p in raw]


def devig_power(odds: Sequence[float]) -> List[float]:
    """Power method: find k > 0 with sum((1/o_i)**k) == 1, p_i = (1/o_i)**k.

    Corrects favourite-longshot bias better than proportional scaling.
    Solved by bisection; k > 1 when there is an overround.
    """
    raw = implied_probs(odds)
    if len(raw) == 1:
        return [1.0]
    lo, hi = 1e-9, 50.0
    # sum(raw**lo) ~ n > 1 ; sum(raw**hi) ~ 0 < 1  -> root bracketed.
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        s = sum(p ** mid for p in raw)
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    probs = [p ** k for p in raw]
    s = sum(probs)
    return [p / s for p in probs]


def devig_shin(odds: Sequence[float]) -> List[float]:
    """Shin's method (insider-trading model of the margin).

    Solves for the insider proportion z in [0, 1):
        p_i(z) = (sqrt(z^2 + 4(1-z) * raw_i^2 / S) - z) / (2(1-z))
    where raw_i = 1/o_i and S = sum(raw).  z is chosen so sum(p_i) == 1.
    Falls back to proportional when there is no overround to remove.
    """
    raw = implied_probs(odds)
    if len(raw) == 1:
        return [1.0]
    total = sum(raw)
    if total <= 1.0:
        return [p / total for p in raw]

    def probs_at(z: float) -> List[float]:
        if z >= 1.0:
            z = 1.0 - 1e-12
        denom = 2.0 * (1.0 - z)
        return [
            (math.sqrt(z * z + 4.0 * (1.0 - z) * (r * r) / total) - z) / denom
            for r in raw
        ]

    lo, hi = 0.0, 0.999999
    # sum(probs_at(0)) = sqrt(total) > 1 ; sum decreases towards <= 1 as z -> 1.
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if sum(probs_at(mid)) > 1.0:
            lo = mid
        else:
            hi = mid
    probs = probs_at(0.5 * (lo + hi))
    s = sum(probs)
    return [p / s for p in probs]


_METHODS = {
    "proportional": devig_proportional,
    "basic": devig_proportional,
    "power": devig_power,
    "shin": devig_shin,
}


def devig(odds: Sequence[float], method: str = "power") -> List[float]:
    """De-vig a full market (all mutually exclusive outcomes).

    ``method``: "power" (default), "shin" or "proportional".
    Returns fair probabilities summing to 1.  Only meaningful when the
    odds cover *every* outcome of the market (e.g. both sides of an
    over/under, all three 1X2 prices) from the same bookmaker snapshot.
    """
    try:
        fn = _METHODS[method.lower()]
    except KeyError:
        raise ValueError(f"unknown devig method {method!r}; use {sorted(_METHODS)}")
    return fn(list(odds))


def fair_odds(p_win: float, p_push: float = 0.0, p_lose: float | None = None) -> float:
    """Fair decimal odds for a (win, push, lose) stake-fraction triple.

    EV = 0  =>  p_win*(o-1) - p_lose = 0  =>  o = 1 + p_lose/p_win.
    Pushes return the stake, so they do not enter except via p_lose.
    Returns inf when the bet can never win.
    """
    if p_lose is None:
        p_lose = max(0.0, 1.0 - p_win - p_push)
    if p_win <= 0.0:
        return math.inf
    return 1.0 + p_lose / p_win


def expected_value(triple: ProbTriple, odds: float) -> float:
    """EV per unit stake: p_win*(odds-1) - p_lose  (push returns stake)."""
    p_win, _p_push, p_lose = triple
    if odds <= 1.0:
        raise ValueError(f"decimal odds must be > 1.0, got {odds!r}")
    return p_win * (odds - 1.0) - p_lose


def edge_vs_market(triple: ProbTriple, market_odds: float) -> float:
    """Relative edge: fair_odds / market_odds inverted, i.e. EV-based edge.

    Positive means the model price is shorter than the bookmaker price.
    """
    fo = fair_odds(triple[0], triple[1], triple[2])
    if math.isinf(fo):
        return -1.0
    return market_odds / fo - 1.0


def alpha_for_phase(phase: str | None) -> float:
    """Model blend weight for a state-manager phase (default EARLY)."""
    if not phase:
        return PHASE_ALPHA["EARLY"]
    return PHASE_ALPHA.get(str(phase).upper(), PHASE_ALPHA["EARLY"])


def blend_with_market(
    p_model: float,
    p_market: float,
    alpha: float | None = None,
    phase: str | None = None,
) -> float:
    """Shrink a model probability towards the de-vigged market probability.

    THE calibration definition for the whole system (lane D):
        logit(p_cal) = alpha*logit(p_model) + (1-alpha)*logit(p_market)
    Logit blending keeps p_cal strictly between p_model and p_market
    and behaves sanely near 0/1, unlike the old linear blend that
    coexisted with a logit blend in the ranker (lane C P0-2: same input
    gave two different p_cal).  Ranker/pipeline/confidence all call
    calibrate()/blend_with_market() here; nobody re-implements it.
    """
    if alpha is None:
        alpha = alpha_for_phase(phase)
    alpha = min(1.0, max(0.0, alpha))
    pm = min(0.999, max(0.001, float(p_model)))
    pk = min(0.999, max(0.001, float(p_market)))
    logit = (alpha * math.log(pm / (1.0 - pm))
             + (1.0 - alpha) * math.log(pk / (1.0 - pk)))
    return 1.0 / (1.0 + math.exp(-logit))


def blend_probs(
    model_probs: Sequence[float],
    market_probs: Sequence[float],
    alpha: float | None = None,
    phase: str | None = None,
) -> List[float]:
    """Blend two full distributions element-wise and renormalise to sum 1."""
    if len(model_probs) != len(market_probs):
        raise ValueError("model and market distributions must have equal length")
    blended = [
        blend_with_market(pm, pk, alpha=alpha, phase=phase)
        for pm, pk in zip(model_probs, market_probs)
    ]
    s = sum(blended)
    if s <= 0:
        raise ValueError("blended probabilities sum to zero")
    return [p / s for p in blended]


def blend_triple(
    model: ProbTriple,
    market: ProbTriple,
    alpha: float | None = None,
    phase: str | None = None,
) -> ProbTriple:
    """Blend (p_win, p_push, p_lose) triples; result renormalised to sum 1."""
    out = blend_probs(list(model), list(market), alpha=alpha, phase=phase)
    return (out[0], out[1], out[2])


def sanity_gap(p_model: float, p_market_devigged: float) -> float:
    """Absolute gap model vs market; large gaps must be explained, not bet.

    Ranker guidance: prematch |gap| > ~0.12 on a main market usually means
    missing information (lineup, motivation, data error), not free edge.
    """
    return abs(p_model - p_market_devigged)


# --------------------------------------------------------------------------
# Calibration: alpha shrinkage now, Platt/isotonic hooks for later,
# shadow records so the fit uses real logged outcomes (>= 4 rounds).
#
# Evidence (vong 18): model said ~56.8% average, won 40% on max-edge
# picks (n=20, selection-biased).  That justified shrinking towards
# the market, but alpha 0.18 over-shrank the lane-A hybrid whose mu is
# aggregate-calibrated on 4,006 valid+test matches; lane D set alpha
# EARLY 0.40 (see PHASE_ALPHA).  p_cal is the logit blend above.
# Per-pick vong-18 records are not in lane B's scope, so a true Brier /
# ECE for vong 18 cannot be computed here; brier_score()/ece() below
# compute them from shadow records once they exist.  (Illustrative
# only: if every pick had p=0.568 and 40% won, Brier would be
# 0.4*(1-0.568)^2 + 0.6*0.568^2 ~= 0.268 -- an aggregate approximation,
# NOT the real per-pick Brier.)
# --------------------------------------------------------------------------

MIN_CALIBRATION_ROUNDS = 4
MIN_CALIBRATION_RECORDS = 100


def calibrate(
    p_raw: float,
    p_market: float,
    alpha: float | None = None,
    phase: str | None = None,
) -> float:
    """Calibrated probability: shrink raw model prob towards the market.

    Alpha by phase in PHASE_ALPHA (EARLY 0.40, HALF_TIME 0.55).
    Monotonic in
    p_raw for fixed market/alpha, and always between p_raw and p_market.
    """
    return blend_with_market(p_raw, p_market, alpha=alpha, phase=phase)


def shadow_record(
    *,
    match_id: str,
    engine: str,
    market: str,
    period: str,
    selection: str,
    line: float | None,
    p_raw: float,
    p_market: float,
    phase: str = "EARLY",
    alpha: float | None = None,
    odds: float | None = None,
    outcome: float | None = None,
    round_id: str | None = None,
) -> dict:
    """One shadow-calibration log row (schema for fitting after >=4 rounds).

    Log EVERY candidate the ranker scores (not only the chosen bet), or
    the calibration fit will be selection-biased.  ``outcome`` is filled
    after the match: 1.0 win, 0.5 push/half, 0.0 lose (stake-fraction
    convention).  ``p_cal`` is derived at log time so later alpha changes
    never rewrite history.
    """
    a = alpha_for_phase(phase) if alpha is None else alpha
    return {
        "match_id": match_id,
        "round_id": round_id,
        "engine": engine,
        "market": market,
        "period": period,
        "selection": selection,
        "line": line,
        "phase": phase,
        "p_raw": p_raw,
        "p_market": p_market,
        "alpha": a,
        "p_cal": calibrate(p_raw, p_market, alpha=a),
        "odds": odds,
        "outcome": outcome,
    }


def _settled(records: Iterable[dict], prob_key: str) -> list[tuple[float, float]]:
    pairs = []
    for rec in records:
        p = rec.get(prob_key)
        y = rec.get("outcome")
        if p is None or y is None:
            continue
        pairs.append((float(p), float(y)))
    return pairs


def brier_score(records: Iterable[dict], prob_key: str = "p_cal") -> float:
    """Mean squared error of probabilities vs outcomes (lower is better).

    Compare p_raw vs p_cal vs p_market on the same shadow records; the
    market is the bar to beat, per the vong-18 lesson.
    """
    pairs = _settled(records, prob_key)
    if not pairs:
        raise ValueError("no settled records with outcome to score")
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs)


def ece(records: Iterable[dict], prob_key: str = "p_cal", bins: int = 10) -> float:
    """Expected Calibration Error: bin-weighted |mean p - mean outcome|."""
    pairs = _settled(records, prob_key)
    if not pairs:
        raise ValueError("no settled records with outcome to score")
    total = len(pairs)
    err = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        bucket = [(p, y) for p, y in pairs if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if not bucket:
            continue
        mean_p = sum(p for p, _ in bucket) / len(bucket)
        mean_y = sum(y for _, y in bucket) / len(bucket)
        err += (len(bucket) / total) * abs(mean_p - mean_y)
    return err


def calibration_report(records: Iterable[dict]) -> dict:
    """Brier + ECE for p_raw / p_cal / p_market plus mean-p vs hit rate."""
    records = list(records)
    report: dict = {"n": len(_settled(records, "p_cal"))}
    for key in ("p_raw", "p_cal", "p_market"):
        pairs = _settled(records, key)
        if pairs:
            report[key] = {
                "brier": brier_score(records, key),
                "ece": ece(records, key),
                "mean_p": sum(p for p, _ in pairs) / len(pairs),
                "hit_rate": sum(y for _, y in pairs) / len(pairs),
            }
    return report


def _require_fit_sample(records: list[dict], rounds_observed: int) -> list[tuple[float, float]]:
    """Guard: never fit Platt/isotonic on a small sample and then claim it."""
    if rounds_observed < MIN_CALIBRATION_ROUNDS:
        raise ValueError(
            f"calibration fit needs >= {MIN_CALIBRATION_ROUNDS} rounds of shadow "
            f"records, got {rounds_observed}; keep alpha shrinkage until then"
        )
    pairs = _settled(records, "p_raw")
    if len(pairs) < MIN_CALIBRATION_RECORDS:
        raise ValueError(
            f"calibration fit needs >= {MIN_CALIBRATION_RECORDS} settled records, "
            f"got {len(pairs)}; keep alpha shrinkage until then"
        )
    return pairs


def platt_apply(p: float, a: float, b: float) -> float:
    """Platt scaling: sigmoid(a * logit(p) + b).  Monotonic if a > 0."""
    p = min(1.0 - 1e-12, max(1e-12, p))
    logit = math.log(p / (1.0 - p))
    return 1.0 / (1.0 + math.exp(-(a * logit + b)))


def fit_platt(records: Iterable[dict], rounds_observed: int) -> tuple[float, float]:
    """Fit Platt (a, b) on shadow records by Newton iterations.

    Refuses small samples (see _require_fit_sample).  Returns (a, b) for
    platt_apply; a < 1 means the raw model is overconfident.
    """
    pairs = _require_fit_sample(list(records), rounds_observed)
    xs = []
    for p, y in pairs:
        p = min(1.0 - 1e-9, max(1e-9, p))
        xs.append((math.log(p / (1.0 - p)), y))
    a, b = 1.0, 0.0
    for _ in range(100):
        ga = gb = haa = hab = hbb = 0.0
        for x, y in xs:
            q = 1.0 / (1.0 + math.exp(-(a * x + b)))
            d = q - y
            w = max(q * (1.0 - q), 1e-12)
            ga += d * x
            gb += d
            haa += w * x * x
            hab += w * x
            hbb += w
        det = haa * hbb - hab * hab
        if abs(det) < 1e-14:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        a -= da
        b -= db
        if abs(da) < 1e-10 and abs(db) < 1e-10:
            break
    return (a, b)


def fit_isotonic(records: Iterable[dict], rounds_observed: int) -> list[tuple[float, float]]:
    """Fit isotonic regression (pool-adjacent-violators) on shadow records.

    Returns breakpoints [(p_raw_threshold, p_cal), ...] sorted by p_raw,
    monotonic non-decreasing.  Refuses small samples.
    """
    pairs = sorted(_require_fit_sample(list(records), rounds_observed))
    # PAV: blocks of (sum_y, count, max_p)
    blocks: list[list[float]] = []
    for p, y in pairs:
        blocks.append([y, 1.0, p])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            top = blocks.pop()
            blocks[-1][0] += top[0]
            blocks[-1][1] += top[1]
            blocks[-1][2] = top[2]
    return [(blk[2], blk[0] / blk[1]) for blk in blocks]


def isotonic_apply(p: float, breakpoints: Sequence[tuple[float, float]]) -> float:
    """Apply fitted isotonic breakpoints (step function, monotonic)."""
    if not breakpoints:
        raise ValueError("empty isotonic breakpoints")
    for threshold, value in breakpoints:
        if p <= threshold:
            return value
    return breakpoints[-1][1]


__all__ = [
    "PHASE_ALPHA",
    "ProbTriple",
    "implied_probs",
    "overround",
    "devig",
    "devig_proportional",
    "devig_power",
    "devig_shin",
    "fair_odds",
    "expected_value",
    "edge_vs_market",
    "alpha_for_phase",
    "blend_with_market",
    "blend_probs",
    "blend_triple",
    "sanity_gap",
    "MIN_CALIBRATION_ROUNDS",
    "MIN_CALIBRATION_RECORDS",
    "calibrate",
    "shadow_record",
    "brier_score",
    "ece",
    "calibration_report",
    "platt_apply",
    "fit_platt",
    "fit_isotonic",
    "isotonic_apply",
]

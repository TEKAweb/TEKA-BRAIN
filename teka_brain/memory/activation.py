"""TEK01.6 Phase 3.1 — ACT-R-inspired activation model for declarative memory.

Adapted from the *published equations* of the ACT-R declarative memory
literature (no source code from any ACT-R implementation is imported or
copied; only the mathematical forms are re-implemented on TEKA's own store):

- Base-level activation (exact form):
      B_i(t) = ln( sum_j (t - t_j)^(-d) )
  over presentation times t_j. Reference: Anderson & Schooler (1991);
  Anderson & Lebiere (1998), "The Atomic Components of Thought".
- Optimized-learning approximation (persistence-friendly form):
      B_i(t) = alpha + ln(n) - d * ln(T)
  with n presentations over lifetime T. Reference: Anderson & Lebiere
  (1998), base-level learning equation. TEKA always has (n, T) persisted
  in the ``experience`` table; exact per-access history is bounded (k=8).
- Partial matching with a mismatch penalty ``M`` per unmatched cue share.
- Retrieval threshold ``tau``: candidates below tau fail to retrieve
  (no junk results).
- Retrieval latency index  latency_i = F * exp(-B_i)  (ACT-R latency
  equation; treated as a *predictive index*, not a wall-clock claim).
- Spreading activation from context sources (Anderson & Pirolli 1984).

TEKA-specific adaptations and their justification
-------------------------------------------------
1. "Presentations" = creation + recorded successful retrievals
   (``memory_access`` table, bounded to the k most recent entries per
   memory, k=8). ACT-R practice keeps a limited presentation history; the
   power-law terms older than the retained window contribute a vanishing
   share of the sum (each is dominated by newer terms), and the residual
   is estimated with a documented upper-bound term (see
   ``base_level_from_history``).
2. Time units: all timestamps are epoch seconds. Ranking is *invariant*
   to the time unit: scaling every (t - t_j) by c adds the constant
   -d*ln(c) to every candidate's base level, which does not change order.
3. Determinism first: logistic retrieval noise is OFF by default
   (sigma=0). An optional seeded generator can enable noise for
   experiments without breaking the deterministic contract.
4. Every additive term has a defined interpretation (nats on the
   log-odds scale) and is individually ablatable:

       A_i = B_i (recency+frequency)
           + S_i (context compatibility, additive in log space)
           + P_i (partial-cue match bonus)
           - M_i (mismatch penalty)
           + O_i (outcome-quality weight)
           + noise

No coefficient is tuned to force a benchmark PASS; default values come
from the ACT-R literature (d=0.5) or are calibration targets measured in
``benchmarks/memory_intelligence/run.py`` (tau, pm_weight) and reported
honestly, including negative results.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

# ACT-R default decay parameter (Anderson & Lebiere 1998; also the
# power-law of practice / forgetting literature).
DEFAULT_DECAY = 0.5
# Retained presentation history per memory (creation + k retrievals).
DEFAULT_HISTORY_K = 8
# Clamp for time differences so that (t - t_j)^(-d) never divides by zero.
_MIN_DT = 1e-6


@dataclass
class ActivationConfig:
    """Configuration of the activation model.

    Every field documents where its value comes from:

    - ``decay`` d: ACT-R default 0.5 (literature).
    - ``alpha``: base-level scale (ln C in ACT-R). 0.0 keeps the model
      in "pure recency/frequency" units; ranking between candidates with
      the same (n, T) is unaffected by alpha.
    - ``history_k``: retained per-access history bound (storage budget).
    - ``tau``: retrieval threshold (nats). **Default None (disabled):**
      the absolute activation scale depends on the time base — with
      wall-clock epoch seconds the base level drifts downward forever
      (a one-day-old memory already sits near \u22125.7 nats), so a fixed
      threshold would silently disable retrieval. Enable a numeric tau
      only when the time base is controlled (benchmarks inject virtual
      time and calibrate tau there).
    - ``ctx_transfer``: multiplicative factor applied to cross-context
      matches (0.5 = one nat penalty in log space, ln(0.5) = -0.69).
      Wildcard (empty context) matches without penalty.
    - ``pm_weight``: partial-cue bonus weight (nats per full match).
    - ``mismatch_penalty`` M: penalty per unit of unmatched cue share.
    - ``o_weight``: outcome-quality weight (nats for a proven success).
    - ``noise_sigma``: logistic retrieval noise scale (0 = deterministic).
    - ``latency_factor`` F: predictive latency index scale.
    - ``tiebreak``: deterministic result tie-break — "recency" (default:
      newer created_at first) or "id" (ablations that must remove ALL
      recency influence from an arm, including the tie-break).
    """

    decay: float = DEFAULT_DECAY
    alpha: float = 0.0
    history_k: int = DEFAULT_HISTORY_K
    tau: Optional[float] = None
    ctx_transfer: float = 0.5
    pm_weight: float = 2.0
    mismatch_penalty: float = 1.0
    o_weight: float = 1.0
    noise_sigma: float = 0.0
    latency_factor: float = 1.0
    tiebreak: str = "recency"

    def to_dict(self) -> Dict[str, float]:
        return {k: getattr(self, k) for k in (
            "decay", "alpha", "history_k", "tau", "ctx_transfer", "pm_weight",
            "mismatch_penalty", "o_weight", "noise_sigma", "latency_factor")}

    def validate(self) -> None:
        """Fail fast on nonsensical configuration (explicit error handling)."""
        # decay=0 is the documented "frequency-only" ablation case
        # ((t - t_j)^0 = 1: base level collapses to ln(n)); d>0 required
        # for real recency sensitivity.
        if not (0.0 <= self.decay < 2.0):
            raise ValueError(f"decay must be in [0,2): {self.decay}")
        if self.history_k < 1:
            raise ValueError(f"history_k must be >= 1: {self.history_k}")
        if not (0.0 <= self.ctx_transfer <= 1.0):
            raise ValueError(f"ctx_transfer must be in [0,1]: {self.ctx_transfer}")
        if self.pm_weight < 0 or self.mismatch_penalty < 0 or self.o_weight < 0:
            raise ValueError("pm_weight/mismatch_penalty/o_weight must be >= 0")
        if self.noise_sigma < 0:
            raise ValueError(f"noise_sigma must be >= 0: {self.noise_sigma}")
        if self.tau is not None and not (-100.0 <= self.tau <= 100.0):
            raise ValueError(f"tau must be in [-100,100] or None: {self.tau}")
        if self.tiebreak not in ("recency", "id"):
            raise ValueError(f"tiebreak must be 'recency' or 'id': "
                             f"{self.tiebreak}")


def base_level_from_history(access_times: Sequence[float], now: float,
                            d: float = DEFAULT_DECAY,
                            k: int = DEFAULT_HISTORY_K) -> float:
    """Exact ACT-R base-level activation from presentation times.

    B(t) = ln( sum_j (t - t_j)^(-d) )

    ``access_times`` should include creation time and every recorded
    retrieval time (oldest last is not required; the function sorts).
    When more than ``k`` presentations exist, the k most recent are used
    exactly and the residual older presentations are estimated as
    ``n_older * (t - t_oldest_retained)^(-d)`` — a documented
    *upper-bound* estimate (every omitted presentation is at least as
    old as the oldest retained one, so its true term is smaller).
    """
    if not access_times:
        raise ValueError("base_level_from_history requires at least one time")
    times = sorted((float(t) for t in access_times), reverse=True)[:k]
    n_total = len(access_times)
    s = 0.0
    for t in times:
        dt = max(_MIN_DT, max(0.0, now - t))
        s += dt ** (-d)
    if n_total > k:
        dt_oldest = max(_MIN_DT, max(0.0, now - times[-1]))
        s += (n_total - k) * dt_oldest ** (-d)
    return math.log(max(_MIN_DT, s))


def base_level_optimized(n: int, age: float,
                         d: float = DEFAULT_DECAY,
                         alpha: float = 0.0) -> float:
    """ACT-R optimized-learning approximation: alpha + ln(n) - d*ln(T).

    Used when exact per-access times are unavailable (e.g., databases
    restored from legacy backups that only carry ``access_count`` and
    ``created_at``). Deterministic and persistence-friendly.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1: {n}")
    return alpha + math.log(n) - d * math.log(max(_MIN_DT, max(0.0, age)))


def context_factor(cue_context: str, mem_context: str,
                   ctx_transfer: float = 0.5) -> float:
    """Context-compatibility factor in (0, 1].

    - same non-empty context  -> 1.0 (no penalty)
    - either side empty       -> 1.0 (wildcard: TEKA treats empty
      context as "any context"; this matches the ``state_key`` layout
      ``<context>|s<n>`` where "" is a legal wildcard bucket)
    - different contexts      -> ctx_transfer (measured transfer, not
      silence: cross-context items stay retrievable, but rank lower)
    """
    if not cue_context or not mem_context or cue_context == mem_context:
        return 1.0
    return float(ctx_transfer)


def retrieval_latency_index(activation: float, F: float = 1.0) -> float:
    """ACT-R latency index: F * exp(-B). Predictive, not a wall-clock claim."""
    return float(F) * math.exp(-float(activation))


class ActivationBreakdown(dict):
    """Explainable per-term breakdown of one candidate's activation.

    Keys: ``base_level``, ``context``, ``partial_match``, ``mismatch``,
    ``outcome``, ``activation``, plus provenance fields. Subclassing
    ``dict`` keeps traces JSON-serializable.
    """


class ActivationModel:
    """Additive ACT-R-inspired activation: A = B + S + P - M + O (+ noise).

    Deterministic by construction (noise off by default). All terms are
    in nats on the same log scale, so the additive combination is
    meaningful and each term is independently ablatable.
    """

    def __init__(self, cfg: Optional[ActivationConfig] = None,
                 rng=None) -> None:
        self.cfg = cfg or ActivationConfig()
        self.cfg.validate()
        self.rng = rng  # optional numpy Generator for seeded noise

    # ---------- term computations ----------
    def base_level(self, *, n: int, created_at: float, now: float,
                   access_times: Optional[Sequence[float]] = None) -> float:
        """Base-level activation, exact when history exists, else optimized."""
        cfg = self.cfg
        if access_times:
            times = list(access_times)
            if not any(abs(t - created_at) < 1e-9 for t in times):
                times.append(created_at)
            return base_level_from_history(times, now, cfg.decay, cfg.history_k)
        age = max(0.0, now - created_at)
        return base_level_optimized(max(1, int(n)), age, cfg.decay, cfg.alpha)

    def context_log_term(self, cue_context: str, mem_context: str) -> float:
        """S_i = ln(context factor) — additive log-space context term."""
        return math.log(max(1e-6, context_factor(
            cue_context, mem_context, self.cfg.ctx_transfer)))

    def partial_match_terms(self, match_ratio: float
                            ) -> Tuple[float, float]:
        """(P_i - M_i) pair for a cue match ratio in [0,1].

        P_i = pm_weight * match_ratio (full cue match = full bonus)
        M_i = mismatch_penalty * (1 - match_ratio) (ACT-R-style penalty)
        A perfect match therefore contributes +pm_weight; a complete
        mismatch contributes -mismatch_penalty.
        """
        r = max(0.0, min(1.0, float(match_ratio)))
        return (self.cfg.pm_weight * r,
                self.cfg.mismatch_penalty * (1.0 - r))

    @staticmethod
    def outcome_quality(reward: Optional[float]) -> float:
        """Outcome quality in [0,1]: 1.0 success (reward>0), 0.5 neutral
        (reward==0 / unknown), 0.0 failure (reward<0). Bounded and
        interpretable; ablatable via ``o_weight``."""
        if reward is None:
            return 0.5
        if reward > 0:
            return 1.0
        if reward < 0:
            return 0.0
        return 0.5

    def score(self, *, n: int, created_at: float, now: float,
              access_times: Optional[Sequence[float]] = None,
              cue_context: str = "", mem_context: str = "",
              match_ratio: float = 1.0, reward: Optional[float] = None
              ) -> ActivationBreakdown:
        """Full activation with explainable per-term breakdown."""
        cfg = self.cfg
        b = self.base_level(n=n, created_at=created_at, now=now,
                            access_times=access_times)
        s = self.context_log_term(cue_context, mem_context)
        p, m = self.partial_match_terms(match_ratio)
        o = cfg.o_weight * self.outcome_quality(reward)
        noise = 0.0
        if cfg.noise_sigma > 0.0 and self.rng is not None:
            # Logistic noise (ACT-R-style): sample u~U(0,1), x = ln(u/(1-u)).
            u = float(self.rng.random())
            u = min(max(u, 1e-9), 1.0 - 1e-9)
            noise = cfg.noise_sigma * math.log(u / (1.0 - u))
        total = b + s + p - m + o + noise
        return ActivationBreakdown(
            base_level=round(b, 6), context=round(s, 6),
            partial_match=round(p, 6), mismatch=round(-m, 6),
            outcome=round(o, 6), noise=round(noise, 6),
            activation=round(total, 6), n=int(n), created_at=created_at,
            now=now)

    def retrieve_latency_index(self, activation: float) -> float:
        return retrieval_latency_index(activation, self.cfg.latency_factor)

    def is_above_threshold(self, activation: float) -> bool:
        """Retrieval-threshold gate. With tau=None (default) the gate is
        open \u2014 ranking, k-limits and bounded pools control junk; a
        numeric tau is only meaningful on a controlled time base."""
        if self.cfg.tau is None:
            return True
        return float(activation) >= self.cfg.tau


def now_ts() -> float:
    """Wall-clock helper (single point to virtualize in benchmarks)."""
    return time.time()

# TEK01.7 — Decision Quality (Phase 5 documentation)

Status: implemented · Module: `teka_brain/planning/decision.py`

## 1. Configurable evaluation policy

`DecisionPolicy` exposes nine weighted criteria, each normalized to sum 1.0
and validated ∈ [0,1]:

`goal_relevance · utility · cost · resource · risk · uncertainty ·
constraint_compliance · evidence_reliability · reversibility`

Defaults: 0.20 / 0.15 / 0.10 / 0.10 / 0.15 / 0.10 / 0.10 / 0.05 / 0.05.
Every score carries a **basis string** (e.g. `"expected_utility=0.60 rescaled
from [-1,1]"`, `"evidence_quality=sparse, uncalibrated ⇒ 0.8 factor"`). No
score exists without a documented basis.

## 2. Selection is not "pick the max"

- Constraint-invalid candidates are **excluded before ranking**, regardless of raw score (verified by benchmark E8).
- Candidates without predictions receive the maximum uncertainty penalty, so a plausible-looking guess cannot beat an evidence-backed plan.
- If the best weighted score is below `policy.abstain_below`, the evaluator **abstains** — abstention is a valid outcome (`DecisionRecord.abstained=True`), not an error.

## 3. The 8-part explanation (mandatory on every decision)

1. `selected` — winning plan + score + strategy
2. `alternatives` — every other candidate with scores
3. `evidence_per_candidate` — full prediction dicts / explicit "no evidence"
4. `criteria_used` — the normalized policy weights (exact version)
5. `rejection_reasons` — per-candidate validation rejections, verbatim
6. `uncertainties` — evidence quality, calibration status, intervals
7. `missing_information` — what would be needed to do better
8. `policy_version` — the exact policy that produced this decision

## 4. Wording contract

Every selection is labelled:
**"Best candidate under the current policy and available evidence."**
This phrase is a constant (`SELECTION_PHRASE`) and appears verbatim in the
record — it is not possible for the code to emit an unconditional claim.

## 5. Execution boundary

`DecisionRecord.requires_external_invocation` is always `True` for selections.
There is no execution path anywhere in the package; the decision is a
recommendation for an external caller. Abstained records set it to `False`.

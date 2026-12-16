"""TEK01.7 — Planning & Decision Quality (فاز ۴).

مرز عمومی تمیز: مستقل از مرورگر/فرانت‌اند/LLM/دیتابیس.
مرز ادغام آینده برای TEKA Communication Engine محفوظ است ولی در این فاز
ساخته نمی‌شود (قرارداد فاز ۱۳).

هشدار صادقانه: هیچ مسیر اجرا در این پکیج نیست. انتخاب برنامه فقط
«recommendation» می‌دهد و نیازمند فراخوانی بیرونی صریح است.
"""

from teka_brain.planning.calibration import (CalibrationError, CalibrationState,
                                             CalibrationTracker, brier_score,
                                             expected_calibration_error,
                                             log_loss, reliability_bins)
from teka_brain.planning.decision import (CandidateEvaluation, DecisionError,
                                          DecisionEvaluator, DecisionExplanation,
                                          DecisionPolicy, DecisionRecord, SELECTION_PHRASE)
from teka_brain.planning.engine import (Action, DecompositionRule, PlanCandidate,
                                        PlanValidationError, PlanningEngine,
                                        ValidationIssue, ValidationResult)
from teka_brain.planning.goals import (ALLOWED_TRANSITIONS, DependencyCycleError,
                                       Goal, GoalError, GoalGraph,
                                       InvalidTransitionError, VALID_STATUSES)
from teka_brain.planning.memory_bridge import (MemoryContributionReport,
                                               MemoryEvidence,
                                               PlanningMemoryBridge)
from teka_brain.planning.metacog import (ABSTENTION_PHRASE, ClarificationRequest,
                                         MetacogError, PlanningMetacognition,
                                         SufficiencyReport,
                                         sufficiency_from_sample_size)
from teka_brain.planning.observation import (Observation, ObservationError,
                                             ObservationLedger,
                                             deterministic_observation_id)
from teka_brain.planning.prediction import (Evidence, OutcomePrediction,
                                            OutcomePredictor, PredictionError)

__all__ = [
    # A — goals
    "Goal", "GoalGraph", "GoalError", "DependencyCycleError", "InvalidTransitionError",
    "VALID_STATUSES", "ALLOWED_TRANSITIONS",
    # B/C — engine
    "PlanningEngine", "Action", "PlanCandidate", "DecompositionRule",
    "PlanValidationError", "ValidationIssue", "ValidationResult",
    # D — prediction
    "OutcomePredictor", "OutcomePrediction", "Evidence", "PredictionError",
    # E/F — decision
    "DecisionEvaluator", "DecisionPolicy", "DecisionRecord", "DecisionExplanation",
    "CandidateEvaluation", "DecisionError", "SELECTION_PHRASE",
    # G — observation
    "ObservationLedger", "Observation", "ObservationError", "deterministic_observation_id",
    # H — calibration
    "CalibrationTracker", "CalibrationState", "CalibrationError",
    "brier_score", "log_loss", "expected_calibration_error", "reliability_bins",
    # I — memory bridge
    "PlanningMemoryBridge", "MemoryEvidence", "MemoryContributionReport",
    # J — metacognition
    "PlanningMetacognition", "SufficiencyReport", "ClarificationRequest",
    "MetacogError", "ABSTENTION_PHRASE", "sufficiency_from_sample_size",
]

__version__ = "0.7.0.phase4"

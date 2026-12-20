"""Test-set evaluation shared by main.py, evaluate.py and every experiment.

Nothing here makes a decision: the model, its checkpoint, its head blend and its kNN memory
are already fixed on the validation split when these functions read the test split.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from src.utils.metrics import (
    _predict,
    apply_threshold,
    detection_at_far,
    detection_by_category,
    evaluate_from_predictions,
    per_class_report,
)

FIXED_FARS = (0.001, 0.005, 0.01)


def fixed_far_report(y_val, s_val, y_te, s_te, fars=FIXED_FARS) -> List[Dict]:
    """Detection rate at low false alarm rates, read in two ways.

    ``test_roc``: threshold read on the test ROC curve (comparable across methods, optimistic).
    ``validation_threshold``: threshold fixed on the validation flows, then applied to the test
    flows; ``far_obtained`` shows how well the target false alarm rate transfers.
    """
    rows = []
    for far in fars:
        roc = detection_at_far(y_te, s_te, far)
        val = apply_threshold(y_te, s_te, detection_at_far(y_val, s_val, far)["threshold"])
        rows.append({"target_far": far, "test_roc_detection": roc["detection_rate"],
                     "test_roc_false_alarms": roc["false_alarms"],
                     "validation_threshold_detection": val["detection_rate"], "far_obtained": val["far"]})
    return rows


def evaluate_probabilities(d, p_val: np.ndarray, p_te: np.ndarray, preds=None) -> Dict:
    """Every reported quantity, from the class probabilities of one fitted method."""
    preds = p_te.argmax(1) if preds is None else preds
    out = {"metrics": evaluate_from_predictions(d.y_te, preds, p_te),
           "per_class": per_class_report(d.y_te, preds, d.class_names)}
    if d.num_classes == 2 and p_val is not None and len(d.y_val):
        out["fixed_far"] = fixed_far_report(d.y_val, p_val[:, 1], d.y_te, p_te[:, 1])
    if d.y_aux_te is not None:
        out["detection_by_category"] = detection_by_category(d.y_te, preds, d.y_aux_te, d.aux_names)
    return out


def evaluate_model(model, d, device: str) -> Tuple[Dict, np.ndarray, np.ndarray]:
    preds, p_te = _predict(model, d.X_te, device)
    p_val = _predict(model, d.X_val, device)[1] if len(d.y_val) else None
    return evaluate_probabilities(d, p_val, p_te, preds), p_val, p_te


def inference_components(model, d, device: str, blends) -> Dict[str, np.ndarray]:
    """Test probabilities of ONE trained model with its inference options switched on one by one.

    Isolates the head blend and the kNN memory from the training (nothing is retrained).
    """
    memory, blend = getattr(model, "memory", None), model.head_blend
    out: Dict[str, np.ndarray] = {}
    try:
        model.memory = None
        has_aux = getattr(model, "aux_head", None) is not None and model.aux_normal_index >= 0
        for w in (sorted({0.0, *blends, 1.0}) if has_aux else [0.0]):
            model.head_blend = float(w)
            name = "detection head only" if w == 0 else "category head only" if w == 1 else f"blend {w:g}"
            out[name] = _predict(model, d.X_te, device)[1]
        model.head_blend = blend
        out["selected blend, no memory"] = _predict(model, d.X_te, device)[1]
    finally:
        model.memory, model.head_blend = memory, blend
    out["selected blend + selected memory"] = _predict(model, d.X_te, device)[1]
    return out

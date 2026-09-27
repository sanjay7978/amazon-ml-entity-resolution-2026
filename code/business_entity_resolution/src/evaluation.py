"""
evaluation.py — Entity-level macro F0.5 evaluation for entity resolution.

Competition metric: macro F0.5 = average per-S1-entity F0.5 score.
  F0.5 = (1 + 0.5²) × P × R / (0.5² × P + R)
       = 1.25 × P × R / (0.25 × P + R)

Precision is weighted 4× over recall in the harmonic mean.

For true zero-match (singleton) entities:
  - Predicting empty set → F0.5 = 1.0
  - Predicting any match → F0.5 = 0.0  (all predictions are FP)
"""

from collections import defaultdict
from typing import Dict, Set

import numpy as np


# ---------------------------------------------------------------------------
# Core metric
# ---------------------------------------------------------------------------

def entity_f05(tp: int, fp: int, fn: int) -> float:
    """
    Compute F0.5 from entity-level confusion counts.

    Parameters
    ----------
    tp : true positives  (correct match predictions)
    fp : false positives (wrong match predictions)
    fn : false negatives (missed true matches)
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    denom = 0.25 * precision + recall
    if denom == 0:
        return 0.0
    return 1.25 * precision * recall / denom


# ---------------------------------------------------------------------------
# Predictions from scored pairs
# ---------------------------------------------------------------------------

def predictions_from_scores(
    val_pairs: list,
    scores: np.ndarray,
    threshold: float,
) -> Dict[str, Set[str]]:
    """
    Convert per-pair scores to per-entity predicted match sets.

    Parameters
    ----------
    val_pairs : list of (s1_id, s23_id, ...) tuples — first two elements used
    scores    : float array of match probabilities, same length as val_pairs
    threshold : pairs with score >= threshold are predicted as matches

    Returns
    -------
    dict  s1_id -> set of predicted matched entity IDs
    """
    preds: Dict[str, Set[str]] = defaultdict(set)
    for (s1_id, s23_id, *_), score in zip(val_pairs, scores):
        if score >= threshold:
            preds[s1_id].add(s23_id)
    return dict(preds)


# ---------------------------------------------------------------------------
# Entity-level macro F0.5
# ---------------------------------------------------------------------------

def compute_macro_f05(
    predictions: Dict[str, Set[str]],
    gt:          Dict[str, Set[str]],
    all_s1_ids:  list = None,
) -> dict:
    """
    Compute macro F0.5 and per-category breakdowns.

    Parameters
    ----------
    predictions : s1_id -> set of predicted match IDs
    gt          : s1_id -> set of true match IDs
    all_s1_ids  : list of ALL S1 entity IDs to evaluate (defaults to gt.keys()).
                  Pass this to ensure entities with zero predictions are included.

    Returns
    -------
    dict with keys:
      macro_f05, precision_macro, recall_macro,
      n_entities, n_singleton, n_one_match, n_multi_match,
      by_category: {singleton, one_match, multi_match} -> {f05, n, tp, fp, fn}
    """
    if all_s1_ids is None:
        all_s1_ids = list(gt.keys())

    scores_all     = []
    scores_sing    = []
    scores_one     = []
    scores_multi   = []
    total_tp = total_fp = total_fn = 0

    for s1id in all_s1_ids:
        true_ms  = gt.get(s1id, set())
        pred_ms  = predictions.get(s1id, set())
        tp = len(true_ms & pred_ms)
        fp = len(pred_ms - true_ms)
        fn = len(true_ms - pred_ms)
        # Correct empty prediction for a zero-match entity scores 1.0
        if len(true_ms) == 0 and len(pred_ms) == 0:
            sc = 1.0
        else:
            sc = entity_f05(tp, fp, fn)

        scores_all.append(sc)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        n = len(true_ms)
        if n == 0:
            scores_sing.append(sc)
        elif n == 1:
            scores_one.append(sc)
        else:
            scores_multi.append(sc)

    macro_f05 = float(np.mean(scores_all)) if scores_all else 0.0
    p_micro   = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    r_micro   = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0

    return {
        'macro_f05':        macro_f05,
        'precision_micro':  p_micro,
        'recall_micro':     r_micro,
        'n_entities':       len(all_s1_ids),
        'n_singleton':      len(scores_sing),
        'n_one_match':      len(scores_one),
        'n_multi_match':    len(scores_multi),
        'f05_singleton':    float(np.mean(scores_sing))  if scores_sing  else float('nan'),
        'f05_one_match':    float(np.mean(scores_one))   if scores_one   else float('nan'),
        'f05_multi_match':  float(np.mean(scores_multi)) if scores_multi else float('nan'),
        'total_tp':         total_tp,
        'total_fp':         total_fp,
        'total_fn':         total_fn,
    }

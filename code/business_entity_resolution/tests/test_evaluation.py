"""
test_evaluation.py — Unit tests for src/evaluation.py (Phase 3 entity-level metrics)
"""

import sys
import os
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from evaluation import (
    entity_f05,
    predictions_from_scores,
    compute_macro_f05,
)


# ---------------------------------------------------------------------------
# entity_f05
# ---------------------------------------------------------------------------

class TestEntityF05(unittest.TestCase):

    def test_perfect_prediction(self):
        # TP=2, FP=0, FN=0 → F0.5=1.0
        self.assertAlmostEqual(entity_f05(2, 0, 0), 1.0)

    def test_no_predictions_no_matches_singleton(self):
        # TP=0, FP=0, FN=0 → precision=0/0=0, recall=0/0=0 → denom=0 → 0.0
        # BUT: a singleton that predicts nothing should score 1.0 via compute_macro_f05
        # entity_f05(0,0,0) itself returns 0.0 (no signal); the macro function handles 1.0
        self.assertAlmostEqual(entity_f05(0, 0, 0), 0.0)

    def test_all_fp_singleton_entity(self):
        # TP=0, FP=1, FN=0 → precision=0, recall=0/0=0 → 0.0
        self.assertAlmostEqual(entity_f05(0, 1, 0), 0.0)

    def test_all_fn(self):
        # TP=0, FP=0, FN=2 → precision=0/0=0, recall=0 → 0.0
        self.assertAlmostEqual(entity_f05(0, 0, 2), 0.0)

    def test_precision_weighted_over_recall(self):
        # High precision, low recall should beat high recall, low precision
        # P=1.0, R=0.5: F0.5 = 1.25*1.0*0.5 / (0.25*1.0+0.5) = 0.625/0.75 ≈ 0.833
        f_high_p = entity_f05(1, 0, 1)  # P=1, R=0.5
        # P=0.5, R=1.0: F0.5 = 1.25*0.5*1.0 / (0.25*0.5+1.0) = 0.625/1.125 ≈ 0.556
        f_high_r = entity_f05(1, 1, 0)  # P=0.5, R=1.0
        self.assertGreater(f_high_p, f_high_r)

    def test_perfect_precision_half_recall(self):
        f = entity_f05(1, 0, 1)  # TP=1, FP=0, FN=1
        expected = 1.25 * 1.0 * 0.5 / (0.25 * 1.0 + 0.5)
        self.assertAlmostEqual(f, expected, places=10)

    def test_half_precision_perfect_recall(self):
        f = entity_f05(1, 1, 0)  # TP=1, FP=1, FN=0
        expected = 1.25 * 0.5 * 1.0 / (0.25 * 0.5 + 1.0)
        self.assertAlmostEqual(f, expected, places=10)

    def test_returns_float(self):
        self.assertIsInstance(entity_f05(1, 0, 0), float)

    def test_range_0_to_1(self):
        for tp, fp, fn in [(0,0,0),(1,0,0),(0,1,0),(0,0,1),(2,1,1),(3,0,2)]:
            f = entity_f05(tp, fp, fn)
            self.assertGreaterEqual(f, 0.0)
            self.assertLessEqual(f, 1.0 + 1e-9)


# ---------------------------------------------------------------------------
# predictions_from_scores
# ---------------------------------------------------------------------------

class TestPredictionsFromScores(unittest.TestCase):

    def _pairs(self):
        return [('s1a', 's2x'), ('s1a', 's2y'), ('s1b', 's2z')]

    def test_threshold_above_all(self):
        pairs  = self._pairs()
        scores = np.array([0.3, 0.4, 0.5])
        preds  = predictions_from_scores(pairs, scores, threshold=0.9)
        self.assertEqual(preds, {})

    def test_threshold_zero_all_predicted(self):
        pairs  = self._pairs()
        scores = np.array([0.1, 0.2, 0.3])
        preds  = predictions_from_scores(pairs, scores, threshold=0.0)
        self.assertIn('s1a', preds)
        self.assertIn('s1b', preds)
        self.assertIn('s2x', preds['s1a'])
        self.assertIn('s2y', preds['s1a'])
        self.assertIn('s2z', preds['s1b'])

    def test_partial_threshold(self):
        pairs  = self._pairs()
        scores = np.array([0.3, 0.7, 0.5])
        preds  = predictions_from_scores(pairs, scores, threshold=0.6)
        self.assertNotIn('s2x', preds.get('s1a', set()))
        self.assertIn('s2y', preds.get('s1a', set()))
        self.assertNotIn('s2z', preds.get('s1b', set()))

    def test_returns_dict(self):
        preds = predictions_from_scores([], np.array([]), 0.5)
        self.assertIsInstance(preds, dict)

    def test_values_are_sets(self):
        pairs  = self._pairs()
        scores = np.array([0.9, 0.9, 0.9])
        preds  = predictions_from_scores(pairs, scores, 0.5)
        for v in preds.values():
            self.assertIsInstance(v, set)


# ---------------------------------------------------------------------------
# compute_macro_f05
# ---------------------------------------------------------------------------

class TestComputeMacroF05(unittest.TestCase):

    def _run(self, preds, gt, all_ids=None, all_s1_ids=None):
        return compute_macro_f05(preds, gt, all_s1_ids if all_s1_ids is not None else all_ids)

    def test_perfect_predictions(self):
        gt    = {'e1': {'m1', 'm2'}, 'e2': {'m3'}}
        preds = {'e1': {'m1', 'm2'}, 'e2': {'m3'}}
        r     = self._run(preds, gt)
        self.assertAlmostEqual(r['macro_f05'], 1.0)

    def test_all_zero_predictions(self):
        gt = {'e1': {'m1'}, 'e2': {'m2'}}
        r  = self._run({}, gt)
        self.assertAlmostEqual(r['macro_f05'], 0.0)

    def test_singleton_correct_empty_scores_1(self):
        # e1 is singleton (no matches), predicting nothing = F0.5=1.0
        gt    = {'e1': set(), 'e2': {'m1'}}
        preds = {'e2': {'m1'}}
        r     = self._run(preds, gt, all_s1_ids=['e1', 'e2'])
        self.assertAlmostEqual(r['f05_singleton'], 1.0)

    def test_singleton_wrong_prediction_scores_0(self):
        # e1 is singleton, predicting a match = FP = 0.0
        gt    = {'e1': set()}
        preds = {'e1': {'wrong_match'}}
        r     = self._run(preds, gt, all_s1_ids=['e1'])
        self.assertAlmostEqual(r['macro_f05'], 0.0)

    def test_all_singletons_correct(self):
        gt    = {'e1': set(), 'e2': set(), 'e3': set()}
        preds = {}
        r     = self._run(preds, gt, all_s1_ids=['e1', 'e2', 'e3'])
        self.assertAlmostEqual(r['macro_f05'], 1.0)

    def test_category_counts(self):
        gt = {
            'e1': set(),         # singleton
            'e2': {'m1'},        # one match
            'e3': {'m1', 'm2'},  # multi match
        }
        preds = {'e2': {'m1'}, 'e3': {'m1', 'm2'}}
        r = self._run(preds, gt, all_s1_ids=['e1', 'e2', 'e3'])
        self.assertEqual(r['n_singleton'],   1)
        self.assertEqual(r['n_one_match'],   1)
        self.assertEqual(r['n_multi_match'], 1)

    def test_returns_required_keys(self):
        r = self._run({}, {})
        for key in ('macro_f05', 'precision_micro', 'recall_micro',
                    'n_entities', 'n_singleton', 'n_one_match', 'n_multi_match',
                    'f05_singleton', 'f05_one_match', 'f05_multi_match',
                    'total_tp', 'total_fp', 'total_fn'):
            self.assertIn(key, r)

    def test_tp_fp_fn_counts(self):
        gt    = {'e1': {'m1', 'm2'}}
        preds = {'e1': {'m1', 'm3'}}   # TP=m1, FP=m3, FN=m2
        r = self._run(preds, gt)
        self.assertEqual(r['total_tp'], 1)
        self.assertEqual(r['total_fp'], 1)
        self.assertEqual(r['total_fn'], 1)

    def test_precision_recall_micro(self):
        gt    = {'e1': {'m1', 'm2', 'm3'}}
        preds = {'e1': {'m1', 'm2', 'fp'}}  # TP=2, FP=1, FN=1
        r = self._run(preds, gt)
        self.assertAlmostEqual(r['precision_micro'], 2/3)
        self.assertAlmostEqual(r['recall_micro'], 2/3)

    def test_empty_inputs(self):
        r = self._run({}, {})
        self.assertAlmostEqual(r['macro_f05'], 0.0)
        self.assertEqual(r['n_entities'], 0)

    def test_all_s1_ids_includes_unmatched(self):
        # Entity with no pairs in preds AND no matches in gt → singleton → F0.5=1.0
        gt    = {'e1': set()}
        preds = {}  # no predictions at all
        r = self._run(preds, gt, all_s1_ids=['e1'])
        self.assertAlmostEqual(r['macro_f05'], 1.0)

    def test_macro_is_mean_of_per_entity(self):
        gt    = {'e1': {'m1'}, 'e2': {'m2'}}
        preds = {'e1': {'m1'}}   # e1: perfect, e2: missed
        r     = self._run(preds, gt, all_s1_ids=['e1', 'e2'])
        f_e1  = entity_f05(1, 0, 0)  # 1.0
        f_e2  = entity_f05(0, 0, 1)  # 0.0
        expected_macro = (f_e1 + f_e2) / 2
        self.assertAlmostEqual(r['macro_f05'], expected_macro)


if __name__ == '__main__':
    unittest.main()

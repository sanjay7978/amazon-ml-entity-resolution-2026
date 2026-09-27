"""
test_features.py — Unit tests for src/features.py (Phase 3 feature engineering)
"""

import sys
import os
import math
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from features import (
    FEATURE_NAMES, N_FEATURES,
    EntityTokens, build_entity_tokens,
    _make_ngrams, _jaccard, _idf_jaccard,
    compute_pair_features,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _et(name='alpha beta', addr='42 elm street', country='US'):
    from normalize import normalize_name, normalize_address
    norm_name  = normalize_name(name)
    block_name = normalize_name(name, for_blocking=True)
    norm_addr  = normalize_address(addr)
    return build_entity_tokens(norm_name, block_name, norm_addr, country)


def _feat(s1, s23, idf_n=None, idf_a=None, **kw):
    return compute_pair_features(
        s1, s23,
        idf_name=idf_n or {}, idf_addr=idf_a or {},
        **kw
    )


# ---------------------------------------------------------------------------
# Feature registry
# ---------------------------------------------------------------------------

class TestFeatureRegistry(unittest.TestCase):

    def test_n_features(self):
        self.assertEqual(N_FEATURES, 36)

    def test_feature_names_length(self):
        self.assertEqual(len(FEATURE_NAMES), 36)

    def test_feature_names_unique(self):
        self.assertEqual(len(set(FEATURE_NAMES)), 36)


# ---------------------------------------------------------------------------
# _make_ngrams
# ---------------------------------------------------------------------------

class TestMakeNgrams(unittest.TestCase):

    def test_bigrams(self):
        ngs = _make_ngrams('abcd', 2)
        self.assertEqual(ngs, {'ab', 'bc', 'cd'})

    def test_shorter_than_n(self):
        ngs = _make_ngrams('ab', 3)
        self.assertEqual(ngs, {'ab'})

    def test_empty_string(self):
        ngs = _make_ngrams('', 2)
        self.assertEqual(ngs, frozenset())

    def test_returns_frozenset(self):
        self.assertIsInstance(_make_ngrams('hello', 2), frozenset)


# ---------------------------------------------------------------------------
# _jaccard
# ---------------------------------------------------------------------------

class TestJaccard(unittest.TestCase):

    def test_identical(self):
        s = frozenset({'a', 'b', 'c'})
        self.assertAlmostEqual(_jaccard(s, s), 1.0)

    def test_disjoint(self):
        self.assertAlmostEqual(_jaccard(frozenset({'a'}), frozenset({'b'})), 0.0)

    def test_partial(self):
        j = _jaccard(frozenset({'a', 'b'}), frozenset({'b', 'c'}))
        self.assertAlmostEqual(j, 1/3)

    def test_both_empty(self):
        self.assertAlmostEqual(_jaccard(frozenset(), frozenset()), 1.0)

    def test_one_empty(self):
        self.assertAlmostEqual(_jaccard(frozenset({'a'}), frozenset()), 0.0)


# ---------------------------------------------------------------------------
# _idf_jaccard
# ---------------------------------------------------------------------------

class TestIdfJaccard(unittest.TestCase):

    def test_identical_sets(self):
        s = frozenset({'alpha', 'beta'})
        idf = {'alpha': 2.0, 'beta': 3.0}
        j = _idf_jaccard(s, s, idf)
        self.assertAlmostEqual(j, 1.0)

    def test_disjoint_sets(self):
        j = _idf_jaccard(frozenset({'a'}), frozenset({'b'}), {'a': 2.0, 'b': 3.0})
        self.assertAlmostEqual(j, 0.0)

    def test_partial_overlap(self):
        a = frozenset({'x', 'y'})
        b = frozenset({'y', 'z'})
        idf = {'x': 1.0, 'y': 2.0, 'z': 1.0}
        j = _idf_jaccard(a, b, idf)
        self.assertAlmostEqual(j, 2.0 / 4.0)

    def test_unknown_tokens_default_to_1(self):
        a = frozenset({'unk_tok'})
        b = frozenset({'unk_tok'})
        j = _idf_jaccard(a, b, {})
        self.assertAlmostEqual(j, 1.0)

    def test_both_empty(self):
        j = _idf_jaccard(frozenset(), frozenset(), {})
        self.assertAlmostEqual(j, 1.0)

    def test_one_empty(self):
        j = _idf_jaccard(frozenset({'a'}), frozenset(), {'a': 2.0})
        self.assertAlmostEqual(j, 0.0)


# ---------------------------------------------------------------------------
# build_entity_tokens
# ---------------------------------------------------------------------------

class TestBuildEntityTokens(unittest.TestCase):

    def test_returns_entity_tokens(self):
        et = _et()
        self.assertIsInstance(et, EntityTokens)

    def test_fields_populated(self):
        et = _et('alpha beta company', '42 elm street', 'US')
        self.assertIsInstance(et.name_toks,  frozenset)
        self.assertIsInstance(et.block_toks, frozenset)
        self.assertIsInstance(et.addr_toks,  frozenset)
        self.assertIsInstance(et.digits,     frozenset)
        self.assertIsInstance(et.name_bi,    frozenset)
        self.assertIsInstance(et.name_tri,   frozenset)
        self.assertIsInstance(et.addr_tri,   frozenset)

    def test_indic_detection(self):
        et_en   = _et('alpha beta')
        et_ind  = _et('राज एंटरप्राइजेज')
        self.assertFalse(et_en.is_indic)
        self.assertTrue(et_ind.is_indic)

    def test_empty_addr(self):
        et = _et(addr='')
        self.assertEqual(len(et.addr_toks), 0)
        self.assertEqual(len(et.digits), 0)

    def test_country_stored(self):
        et = _et(country='IN')
        self.assertEqual(et.country, 'IN')

    def test_name_toks_nonempty(self):
        et = _et('alpha beta company')
        self.assertGreater(len(et.name_toks), 0)


# ---------------------------------------------------------------------------
# compute_pair_features — shape and range
# ---------------------------------------------------------------------------

class TestComputePairFeaturesShape(unittest.TestCase):

    def test_returns_ndarray(self):
        f = _feat(_et(), _et())
        self.assertIsInstance(f, np.ndarray)

    def test_shape(self):
        f = _feat(_et(), _et())
        self.assertEqual(f.shape, (36,))

    def test_dtype_float32(self):
        f = _feat(_et(), _et())
        self.assertEqual(f.dtype, np.float32)

    def test_all_features_finite(self):
        f = _feat(_et(), _et())
        self.assertTrue(np.all(np.isfinite(f)))

    def test_features_non_negative(self):
        f = _feat(_et(), _et())
        self.assertTrue(np.all(f >= 0))

    def test_most_features_leq_one(self):
        f = _feat(_et(), _et())
        # pool_size_log and name_common_toks can exceed 1.0
        leq1_indices = [i for i, name in enumerate(FEATURE_NAMES)
                        if name not in ('pool_size_log', 'name_common_toks',
                                        'addr_common_toks')]
        for i in leq1_indices:
            self.assertLessEqual(float(f[i]), 1.0 + 1e-6,
                                 f"Feature {FEATURE_NAMES[i]}={f[i]} > 1")


# ---------------------------------------------------------------------------
# compute_pair_features — exact match cases
# ---------------------------------------------------------------------------

class TestComputePairFeaturesExactMatch(unittest.TestCase):

    def _same(self, name='alpha beta company', addr='42 elm street'):
        et = _et(name, addr)
        return _feat(et, et)

    def test_name_exact_match(self):
        f = self._same()
        self.assertAlmostEqual(f[0], 1.0)  # name_exact

    def test_addr_exact_match(self):
        f = self._same()
        self.assertAlmostEqual(f[15], 1.0)  # addr_exact

    def test_name_char_jaccard_perfect(self):
        f = self._same()
        self.assertAlmostEqual(f[2], 1.0)  # name_char2_jac
        self.assertAlmostEqual(f[3], 1.0)  # name_char3_jac

    def test_name_tok_jaccard_perfect(self):
        f = self._same()
        self.assertAlmostEqual(f[4], 1.0)  # name_tok_jac

    def test_addr_tok_jaccard_perfect(self):
        f = self._same()
        self.assertAlmostEqual(f[17], 1.0)  # addr_tok_jac

    def test_country_match(self):
        f = _feat(_et(country='US'), _et(country='US'))
        self.assertAlmostEqual(f[27], 1.0)

    def test_country_mismatch(self):
        f = _feat(_et(country='US'), _et(country='IN'))
        self.assertAlmostEqual(f[27], 0.0)


# ---------------------------------------------------------------------------
# compute_pair_features — dissimilar pair
# ---------------------------------------------------------------------------

class TestComputePairFeaturesDissimilar(unittest.TestCase):

    def test_name_exact_zero_for_different_names(self):
        f = _feat(_et('alpha corp'), _et('zeta inc'))
        self.assertAlmostEqual(f[0], 0.0)

    def test_addr_exact_zero_for_different_addr(self):
        f = _feat(_et(addr='42 elm'), _et(addr='99 oak'))
        self.assertAlmostEqual(f[15], 0.0)

    def test_name_char_jaccard_low(self):
        f = _feat(_et('alpha'), _et('zzzzz'))
        self.assertLess(f[2], 0.5)


# ---------------------------------------------------------------------------
# compute_pair_features — missing address
# ---------------------------------------------------------------------------

class TestMissingAddress(unittest.TestCase):

    def test_s1_addr_empty_flag(self):
        f = _feat(_et(addr=''), _et(addr='42 elm street'))
        self.assertAlmostEqual(f[23], 1.0)  # s1_addr_empty
        self.assertAlmostEqual(f[24], 0.0)  # s23_addr_empty

    def test_s23_addr_empty_flag(self):
        f = _feat(_et(addr='42 elm street'), _et(addr=''))
        self.assertAlmostEqual(f[23], 0.0)
        self.assertAlmostEqual(f[24], 1.0)

    def test_both_empty_addr(self):
        f = _feat(_et(addr=''), _et(addr=''))
        self.assertAlmostEqual(f[23], 1.0)
        self.assertAlmostEqual(f[24], 1.0)


# ---------------------------------------------------------------------------
# compute_pair_features — metadata features
# ---------------------------------------------------------------------------

class TestMetadataFeatures(unittest.TestCase):

    def test_source_is_s3_flag(self):
        f = _feat(_et(), _et(), source_is_s3=True)
        self.assertAlmostEqual(f[28], 1.0)
        f2 = _feat(_et(), _et(), source_is_s3=False)
        self.assertAlmostEqual(f2[28], 0.0)

    def test_retrieval_score_norm(self):
        f = _feat(_et(), _et(), retrieval_score=5.0, pool_max_score=10.0)
        self.assertAlmostEqual(float(f[29]), 5.0 / (10.0 + 1e-9), places=5)

    def test_rank_norm_top_is_zero(self):
        f = _feat(_et(), _et(), rank=1, pool_size=10)
        self.assertAlmostEqual(f[30], 0.0)

    def test_rank_norm_bottom_is_one(self):
        f = _feat(_et(), _et(), rank=10, pool_size=10)
        self.assertAlmostEqual(f[30], 1.0)

    def test_pool_size_log(self):
        f = _feat(_et(), _et(), pool_size=99)
        self.assertAlmostEqual(float(f[31]), math.log(100), places=5)


# ---------------------------------------------------------------------------
# compute_pair_features — script compatibility
# ---------------------------------------------------------------------------

class TestScriptFeatures(unittest.TestCase):

    def test_both_english_script_compat(self):
        f = _feat(_et('alpha corp'), _et('alpha inc'))
        self.assertAlmostEqual(f[14], 1.0)  # name_script_compat

    def test_cross_script_compat_zero(self):
        f = _feat(_et('alpha corp'), _et('राज एंटरप्राइजेज'))
        self.assertAlmostEqual(f[14], 0.0)

    def test_both_indic(self):
        f = _feat(_et('राज एंटरप्राइजेज'), _et('शिव व्यापार'))
        self.assertAlmostEqual(f[13], 1.0)  # name_both_indic
        self.assertAlmostEqual(f[14], 1.0)  # name_script_compat

    def test_indic_flags_s1(self):
        f = _feat(_et('राज एंटरप्राइजेज'), _et('alpha'))
        self.assertAlmostEqual(f[11], 1.0)  # name_is_indic_s1
        self.assertAlmostEqual(f[12], 0.0)  # name_is_indic_s23


# ---------------------------------------------------------------------------
# compute_pair_features — determinism
# ---------------------------------------------------------------------------

class TestDeterminism(unittest.TestCase):

    def test_same_result_multiple_calls(self):
        et1 = _et('alpha beta company', '42 elm street')
        et2 = _et('alpha beta corp',    '43 oak road')
        f1 = _feat(et1, et2)
        f2 = _feat(et1, et2)
        np.testing.assert_array_equal(f1, f2)


if __name__ == '__main__':
    unittest.main()

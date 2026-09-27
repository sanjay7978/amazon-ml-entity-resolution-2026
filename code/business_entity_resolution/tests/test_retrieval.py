"""
test_retrieval.py — Unit tests for src/retrieval.py (Phase 2 IDF-weighted retrieval)
"""

import sys
import os
import math
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from retrieval import (
    IDFNameRetriever,
    IDFAddressRetriever,
    IDFDigitRetriever,
    IDFCombinedRetriever,
    channel_capped_union,
    _top_k,
)


# ---------------------------------------------------------------------------
# Tiny fixtures
# ---------------------------------------------------------------------------

# (entity_id, blocking_name, norm_addr, country)
_RECORDS = [
    ('e1', 'alpha beta company',  '42 elm grove london',    'UK'),
    ('e2', 'alpha gamma services', '99 oak road london',    'UK'),
    ('e3', 'zeta corp',            '42 elm grove london',   'UK'),
    ('e4', 'unique distinctive name', '500 rare street xyz', 'UK'),
    ('e5', 'alpha beta company',  '7 different place',      'UK'),
    # Separate country — should not pollute UK results
    ('f1', 'alpha beta company',  '42 elm grove',           'US'),
    ('f2', 'something else',      '100 main road',          'US'),
    # Devanagari name (cross-script)
    ('g1', 'राज एंटरप्राइजेज',   '42 elm grove london',   'UK'),
]


class TestTopK(unittest.TestCase):

    def test_top_k_exactly_k(self):
        scored = {'a': 3.0, 'b': 1.0, 'c': 2.0}
        result = _top_k(scored, 2)
        self.assertEqual(result, {'a', 'c'})

    def test_top_k_fewer_than_k(self):
        scored = {'a': 1.0, 'b': 2.0}
        result = _top_k(scored, 10)
        self.assertEqual(result, {'a', 'b'})

    def test_top_k_empty(self):
        self.assertEqual(_top_k({}, 5), set())


class TestIDFNameRetriever(unittest.TestCase):

    def setUp(self):
        self.ret = IDFNameRetriever(max_freq=0.9, min_tok_len=3)
        self.ret.build(_RECORDS, verbose=False)

    def test_build_creates_uk_index(self):
        self.assertIn('UK', self.ret._idf)

    def test_idf_range_gte_one(self):
        for country, tok_idf in self.ret._idf.items():
            for tok, idf_val in tok_idf.items():
                self.assertGreaterEqual(idf_val, 1.0,
                    f"IDF({tok}, {country}) = {idf_val} < 1")

    def test_rare_token_higher_idf_than_common(self):
        uk_idf = self.ret._idf.get('UK', {})
        # 'alpha' appears in e1, e2, e4(?), e5 — more common
        # 'unique' appears only in e4 — rarer
        if 'alpha' in uk_idf and 'unique' in uk_idf:
            self.assertGreater(uk_idf['unique'], uk_idf['alpha'])

    def test_query_finds_shared_token(self):
        # 'alpha beta company' shares 'alpha', 'beta' with e1, e5
        scored = self.ret.query_scored('alpha beta company', 'UK')
        self.assertIn('e1', scored)
        self.assertIn('e5', scored)

    def test_query_returns_float_scores(self):
        scored = self.ret.query_scored('alpha beta company', 'UK')
        for v in scored.values():
            self.assertIsInstance(v, float)

    def test_query_country_isolation(self):
        # UK query should not return US entities
        scored = self.ret.query_scored('alpha beta company', 'UK')
        self.assertNotIn('f1', scored)

    def test_query_empty_name_returns_empty(self):
        self.assertEqual(self.ret.query_scored('', 'UK'), {})

    def test_query_no_match_returns_empty(self):
        self.assertEqual(self.ret.query_scored('zzz qqq yyy', 'UK'), {})

    def test_query_with_cap(self):
        result = self.ret.query('alpha beta company', 'UK', cap=1)
        self.assertLessEqual(len(result), 1)

    def test_query_uncapped_returns_set(self):
        result = self.ret.query('alpha beta company', 'UK')
        self.assertIsInstance(result, set)

    def test_deterministic(self):
        s1 = self.ret.query_scored('alpha beta company', 'UK')
        s2 = self.ret.query_scored('alpha beta company', 'UK')
        self.assertEqual(s1, s2)

    def test_idf_formula_correctness(self):
        # Manual check: for a token appearing df times in N records,
        # IDF = log((N+1)/(df+1)) + 1
        uk_idf = self.ret._idf.get('UK', {})
        uk_idx = self.ret._index.get('UK', {})
        N = self.ret._sizes.get('UK', 0)
        for tok, idf_val in list(uk_idf.items())[:5]:
            df = len(uk_idx.get(tok, []))
            expected = math.log((N + 1) / (df + 1)) + 1
            self.assertAlmostEqual(idf_val, expected, places=10)

    def test_cross_script_query_indic(self):
        # Indic tokens in query should not crash; they just won't match
        # English-named entities (different token sets)
        scored = self.ret.query_scored('राज एंटरप्राइजेज', 'UK')
        self.assertIsInstance(scored, dict)


class TestIDFAddressRetriever(unittest.TestCase):

    def setUp(self):
        self.ret = IDFAddressRetriever(max_freq=0.9, min_tok_len=3)
        self.ret.build(_RECORDS, verbose=False)

    def test_shared_address_token_found(self):
        # e1, e3, g1 share address 'elm grove london'
        scored = self.ret.query_scored('42 elm grove london', 'UK')
        self.assertIn('e1', scored)
        self.assertIn('e3', scored)

    def test_cross_script_address_match(self):
        # g1 has Indic name but English address; address-based retrieval should find it
        scored = self.ret.query_scored('42 elm grove london', 'UK')
        self.assertIn('g1', scored)

    def test_empty_addr_returns_empty(self):
        self.assertEqual(self.ret.query_scored('', 'UK'), {})


class TestIDFDigitRetriever(unittest.TestCase):

    def setUp(self):
        self.ret = IDFDigitRetriever(min_len=2, max_freq=0.9)
        self.ret.build(_RECORDS, verbose=False)

    def test_shared_digit_found(self):
        # e1 and e3 and g1 share '42'
        scored = self.ret.query_scored('42 elm grove', 'UK')
        self.assertIn('e1', scored)
        self.assertIn('e3', scored)

    def test_no_digit_returns_empty(self):
        self.assertEqual(self.ret.query_scored('elm grove road', 'UK'), {})

    def test_idf_range(self):
        for country, dseq_idf in self.ret._idf.items():
            for dseq, idf_val in dseq_idf.items():
                self.assertGreaterEqual(idf_val, 1.0)


class TestIDFCombinedRetriever(unittest.TestCase):

    def setUp(self):
        self.name_ret  = IDFNameRetriever(max_freq=0.9)
        self.addr_ret  = IDFAddressRetriever(max_freq=0.9)
        self.digit_ret = IDFDigitRetriever(max_freq=0.9)
        for r in (self.name_ret, self.addr_ret, self.digit_ret):
            r.build(_RECORDS, verbose=False)
        self.combined = IDFCombinedRetriever(
            self.name_ret, self.addr_ret, self.digit_ret,
            w_name=2.0, w_addr=1.0, w_digit=2.0
        )

    def test_combined_score_is_weighted_sum(self):
        ns  = self.name_ret.query_scored('alpha beta company', 'UK')
        as_ = self.addr_ret.query_scored('42 elm grove london', 'UK')
        ds  = self.digit_ret.query_scored('42 elm grove london', 'UK')
        combined = self.combined.query_scored('alpha beta company',
                                              '42 elm grove london', 'UK')
        # Manually verify a specific entity's combined score
        for eid in combined:
            expected = (ns.get(eid, 0) * 2.0 +
                        as_.get(eid, 0) * 1.0 +
                        ds.get(eid, 0) * 2.0)
            self.assertAlmostEqual(combined[eid], expected, places=10)

    def test_entity_with_name_and_addr_match_scores_higher(self):
        # e1 matches on name ('alpha', 'beta') AND address ('42', 'elm', 'grove')
        # e2 matches on name ('alpha') only
        scored = self.combined.query_scored('alpha beta company',
                                            '42 elm grove london', 'UK')
        if 'e1' in scored and 'e2' in scored:
            self.assertGreater(scored['e1'], scored['e2'])

    def test_combined_query_with_cap(self):
        result = self.combined.query('alpha beta company', '42 elm grove', 'UK', cap=2)
        self.assertIsInstance(result, set)
        self.assertLessEqual(len(result), 2)


class TestChannelCappedUnion(unittest.TestCase):

    def setUp(self):
        self.name_ret  = IDFNameRetriever(max_freq=0.9)
        self.addr_ret  = IDFAddressRetriever(max_freq=0.9)
        self.digit_ret = IDFDigitRetriever(max_freq=0.9)
        for r in (self.name_ret, self.addr_ret, self.digit_ret):
            r.build(_RECORDS, verbose=False)

    def test_union_is_superset_of_individual(self):
        ns  = self.name_ret.query_scored('alpha beta', 'UK')
        as_ = self.addr_ret.query_scored('42 elm grove', 'UK')
        union = channel_capped_union(ns, as_, name_cap=5, addr_cap=5)
        name_only = _top_k(ns, 5)
        addr_only = _top_k(as_, 5)
        self.assertTrue(name_only.issubset(union))
        self.assertTrue(addr_only.issubset(union))

    def test_cross_script_rescued_by_addr(self):
        # g1 has Indic name → won't match name channel for English query
        # but shares address tokens → rescued by addr channel
        ns  = self.name_ret.query_scored('alpha beta company', 'UK')
        as_ = self.addr_ret.query_scored('42 elm grove london', 'UK')
        union = channel_capped_union(ns, as_, name_cap=50, addr_cap=50)
        # g1 should appear in addr_scored since it has matching address
        if 'g1' in as_:
            self.assertIn('g1', union)

    def test_union_respects_per_channel_caps(self):
        ns  = self.name_ret.query_scored('alpha beta', 'UK')
        as_ = self.addr_ret.query_scored('42 elm grove', 'UK')
        union = channel_capped_union(ns, as_, name_cap=1, addr_cap=1)
        # Union of top-1 from each channel: at most 2 entities
        self.assertLessEqual(len(union), 2)

    def test_empty_digit_channel(self):
        ns  = self.name_ret.query_scored('alpha beta', 'UK')
        as_ = self.addr_ret.query_scored('42 elm grove', 'UK')
        # digit_scored=None should not crash
        union = channel_capped_union(ns, as_, digit_scored=None)
        self.assertIsInstance(union, set)


if __name__ == '__main__':
    unittest.main()

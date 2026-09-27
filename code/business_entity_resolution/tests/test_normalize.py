"""
test_normalize.py — Unit tests for src/normalize.py
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from normalize import (
    normalize_name,
    normalize_address,
    name_blocking_tokens,
    address_blocking_tokens,
    digit_sequences,
    name_prefix,
    has_indic,
)


class TestNormalizeName(unittest.TestCase):

    def test_none_returns_empty(self):
        self.assertEqual(normalize_name(None), '')

    def test_nan_float_returns_empty(self):
        self.assertEqual(normalize_name(float('nan')), '')

    def test_empty_string_returns_empty(self):
        self.assertEqual(normalize_name(''), '')

    def test_basic_lowercase(self):
        self.assertEqual(normalize_name('ABC Corp'), 'abc corp')

    def test_noise_prefix_stripped(self):
        result = normalize_name('-- Holloway Peak Inc')
        self.assertNotIn('--', result)
        self.assertIn('holloway', result)

    def test_noise_prefix_angle_brackets(self):
        result = normalize_name('<< Team Ecole')
        self.assertNotIn('<<', result)
        self.assertIn('team', result)

    def test_url_extension_removed(self):
        result = normalize_name('rivetindustries.com')
        self.assertNotIn('.com', result)
        self.assertIn('rivetindustries', result)

    def test_url_extension_in_removed(self):
        result = normalize_name('alphacorp.in')
        self.assertNotIn('.in', result)

    def test_latin_accent_normalized(self):
        result = normalize_name('Société Générale')
        # NFKD decomposes accented chars to ASCII
        self.assertIn('soci', result)

    def test_devanagari_preserved(self):
        indic_name = 'राज एंटरप्राइजेज'
        result = normalize_name(indic_name)
        # Indic chars should be preserved (not stripped)
        self.assertTrue(has_indic(result))

    def test_for_blocking_removes_legal_suffix(self):
        result_full  = normalize_name('ABC Corp Limited', for_blocking=False)
        result_block = normalize_name('ABC Corp Limited', for_blocking=True)
        self.assertIn('corp', result_full)
        self.assertNotIn('limited', result_block)

    def test_for_blocking_removes_inc(self):
        result = normalize_name('Acme Inc', for_blocking=True)
        self.assertNotIn('inc', result)
        self.assertIn('acme', result)

    def test_for_blocking_removes_llc(self):
        result = normalize_name('Widget LLC', for_blocking=True)
        self.assertNotIn('llc', result)

    def test_punct_replaced_by_space(self):
        result = normalize_name('A&B, Co.')
        self.assertNotIn('&', result)
        self.assertNotIn(',', result)

    def test_multiple_spaces_collapsed(self):
        result = normalize_name('Alpha   Beta   Corp')
        self.assertNotIn('  ', result)

    def test_the_stripped_in_blocking(self):
        result = normalize_name('The Widget Company', for_blocking=True)
        self.assertNotIn('the', result)


class TestNormalizeAddress(unittest.TestCase):

    def test_none_returns_empty(self):
        self.assertEqual(normalize_address(None), '')

    def test_uppercase_lowercased(self):
        result = normalize_address('123 MAIN STREET')
        self.assertEqual(result, '123 main street')

    def test_all_caps_address(self):
        # S2 addresses are often ALL CAPS
        result = normalize_address('PLOT NO 45 SECTOR 18 GURGAON')
        self.assertEqual(result, result.lower())

    def test_punct_stripped(self):
        result = normalize_address('45, Main St. Suite #3')
        self.assertNotIn(',', result)
        self.assertNotIn('.', result)
        self.assertNotIn('#', result)

    def test_whitespace_collapsed(self):
        result = normalize_address('  123  Main  St  ')
        self.assertNotIn('  ', result)


class TestTokenization(unittest.TestCase):

    def test_name_tokens_min_len(self):
        tokens = name_blocking_tokens('ab abc abcd', min_len=3)
        self.assertNotIn('ab', tokens)
        self.assertIn('abc', tokens)
        self.assertIn('abcd', tokens)

    def test_name_tokens_strips_legal(self):
        tokens = name_blocking_tokens('acme inc corp ltd')
        self.assertNotIn('inc', tokens)
        self.assertNotIn('corp', tokens)
        self.assertNotIn('ltd', tokens)
        self.assertIn('acme', tokens)

    def test_addr_tokens_min_len(self):
        tokens = address_blocking_tokens('123 elm oak blvd', min_len=4)
        # 'elm' is 3 chars → filtered; 'blvd' is a stopword
        self.assertNotIn('123', tokens)   # digit-only tokens may be short
        self.assertNotIn('blvd', tokens)  # in _ADDR_STOP

    def test_addr_tokens_removes_stopwords(self):
        tokens = address_blocking_tokens('north street suite floor')
        for stop in ('north', 'street', 'suite', 'floor'):
            self.assertNotIn(stop, tokens)

    def test_digit_sequences_min_len(self):
        seqs = digit_sequences('ph 9 no 42 code 110001', min_len=2)
        self.assertNotIn('9', seqs)
        self.assertIn('42', seqs)
        self.assertIn('110001', seqs)

    def test_digit_sequences_none_safe(self):
        self.assertEqual(digit_sequences(None), [])
        self.assertEqual(digit_sequences(''), [])

    def test_digit_sequences_no_digits(self):
        self.assertEqual(digit_sequences('abc def ghi'), [])

    def test_name_prefix(self):
        self.assertEqual(name_prefix('alphabet company', 4), 'alph')

    def test_name_prefix_short(self):
        self.assertEqual(name_prefix('ab', 4), 'ab')

    def test_name_prefix_empty(self):
        self.assertEqual(name_prefix('', 4), '')


class TestHasIndic(unittest.TestCase):

    def test_devanagari_detected(self):
        self.assertTrue(has_indic('राज एंटरप्राइजेज'))

    def test_english_not_indic(self):
        self.assertFalse(has_indic('Alpha Corporation'))

    def test_none_safe(self):
        self.assertFalse(has_indic(None))

    def test_empty_safe(self):
        self.assertFalse(has_indic(''))

    def test_mixed_english_indic(self):
        self.assertTrue(has_indic('ABC राज'))


if __name__ == '__main__':
    unittest.main()

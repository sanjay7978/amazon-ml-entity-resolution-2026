"""
retrieval.py — IDF-weighted candidate retrieval for entity resolution.

Replaces Phase 1's simple shared-token-count scoring with inverse document
frequency (IDF) weighting so rare distinctive tokens contribute far more than
common generic tokens.

Scoring formula:
    score(q, candidate) =
        w_name  × Σ_{t ∈ shared_name_toks}   IDF_name(t, country)  +
        w_addr  × Σ_{t ∈ shared_addr_toks}   IDF_addr(t, country)  +
        w_digit × Σ_{d ∈ shared_digit_seqs}   IDF_digit(d, country)

IDF formula (smoothed Laplace, always >= 1):
    IDF(token, country) = log((N + 1) / (df + 1)) + 1

    N  = total records indexed for this country
    df = number of records containing this token in this country

Notes:
  - IDF is computed from corpus token frequencies only; never from ground truth.
  - High-frequency tokens (df > max_freq × N) are excluded for performance;
    large posting lists are slow to iterate and these tokens have low IDF anyway.
  - Country partitioning is preserved from Phase 1.
"""

import math
from collections import defaultdict

from normalize import (
    name_blocking_tokens,
    address_blocking_tokens,
    digit_sequences,
)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _top_k(scored: dict, cap: int) -> set:
    """Return the top-cap entity IDs by score (descending). Ties broken by ID."""
    if len(scored) <= cap:
        return set(scored.keys())
    return {eid for eid, _ in sorted(scored.items(), key=lambda x: -x[1])[:cap]}


def channel_capped_union(
    name_scored: dict,
    addr_scored: dict,
    digit_scored: dict = None,
    name_cap: int = 50,
    addr_cap: int = 50,
    digit_cap: int = 30,
) -> set:
    """
    Union of top-K candidates from each channel.

    This approach preserves cross-script pairs found by address but not name
    while still capping each channel to avoid flooding from any one source.

    Parameters
    ----------
    name_scored  : {entity_id: idf_score} from IDFNameRetriever
    addr_scored  : {entity_id: idf_score} from IDFAddressRetriever
    digit_scored : {entity_id: idf_score} from IDFDigitRetriever (None to skip)
    name_cap     : top-K to take from name channel
    addr_cap     : top-K to take from address channel
    digit_cap    : top-K to take from digit channel
    """
    result = set()
    if name_scored:
        result |= _top_k(name_scored, name_cap)
    if addr_scored:
        result |= _top_k(addr_scored, addr_cap)
    if digit_scored:
        result |= _top_k(digit_scored, digit_cap)
    return result


# ---------------------------------------------------------------------------
# IDFNameRetriever
# ---------------------------------------------------------------------------

class IDFNameRetriever:
    """
    Inverted index on name tokens with IDF-weighted scoring.

    Compared to Phase 1 NameTokenBlocker: query_scored() returns
    Σ IDF(t) for shared tokens instead of a simple shared-token count.

    Parameters
    ----------
    max_freq    : tokens in > max_freq fraction of corpus per country are
                  treated as high-frequency stopwords and excluded from index.
    min_tok_len : minimum token length to index.
    """

    def __init__(self, max_freq: float = 0.0005, min_tok_len: int = 3):
        self.max_freq    = max_freq
        self.min_tok_len = min_tok_len
        self._index      = {}   # country -> {token: [entity_id, ...]}
        self._idf        = {}   # country -> {token: float}
        self._stopwords  = {}   # country -> frozenset
        self._sizes      = {}   # country -> N

    def build(self, records, verbose: bool = True):
        raw   = defaultdict(lambda: defaultdict(list))
        sizes = defaultdict(int)

        for entity_id, blocking_name, _norm_addr, country in records:
            sizes[country] += 1
            for tok in name_blocking_tokens(blocking_name, min_len=self.min_tok_len):
                raw[country][tok].append(entity_id)

        self._index     = {}
        self._idf       = {}
        self._stopwords = {}
        self._sizes     = dict(sizes)

        for country, tok_dict in raw.items():
            N      = sizes[country]
            thresh = max(int(N * self.max_freq), 200)
            stops  = frozenset(
                tok for tok, ids in tok_dict.items() if len(ids) > thresh
            )
            self._stopwords[country] = stops
            self._index[country] = {
                tok: ids for tok, ids in tok_dict.items() if tok not in stops
            }
            self._idf[country] = {
                tok: math.log((N + 1) / (len(ids) + 1)) + 1
                for tok, ids in tok_dict.items()
                if tok not in stops
            }
            if verbose:
                idf_vals = list(self._idf[country].values())
                mn, mx = (min(idf_vals), max(idf_vals)) if idf_vals else (0, 0)
                print(
                    f"  IDFNameRetriever [{country}]: {N:>8,} records | "
                    f"{len(self._index[country]):>7,} tokens | "
                    f"IDF [{mn:.1f}, {mx:.1f}] (thresh={thresh:,})"
                )

    def query_scored(self, blocking_name: str, country: str) -> dict:
        """Return {entity_id: Σ IDF(shared_tokens)}."""
        cidx  = self._index.get(country, {})
        cidf  = self._idf.get(country, {})
        stops = self._stopwords.get(country, frozenset())

        toks = [
            t for t in name_blocking_tokens(blocking_name, min_len=self.min_tok_len)
            if t not in stops
        ]
        if not toks:
            return {}

        scores = defaultdict(float)
        for tok in toks:
            idf_val = cidf.get(tok, 0.0)
            for eid in cidx.get(tok, []):
                scores[eid] += idf_val
        return dict(scores)

    def query(self, blocking_name: str, country: str, cap: int = None) -> set:
        scored = self.query_scored(blocking_name, country)
        if cap is None:
            return set(scored.keys())
        return _top_k(scored, cap)

    @property
    def stopwords(self):
        return self._stopwords

    @property
    def idf(self):
        return self._idf


# ---------------------------------------------------------------------------
# IDFAddressRetriever
# ---------------------------------------------------------------------------

class IDFAddressRetriever:
    """
    Inverted index on address tokens with IDF-weighted scoring.

    Critical for cross-script pairs (English S1 ↔ Indic-script S2/S3) where
    name tokens share zero overlap; address tokens are the only bridge.

    Parameters
    ----------
    max_freq    : high-frequency threshold (lower than name — address tokens
                  like city names are more common but less discriminating).
    min_tok_len : minimum token length (default 4).
    """

    def __init__(self, max_freq: float = 0.0003, min_tok_len: int = 4):
        self.max_freq    = max_freq
        self.min_tok_len = min_tok_len
        self._index      = {}
        self._idf        = {}
        self._stopwords  = {}
        self._sizes      = {}

    def build(self, records, verbose: bool = True):
        raw   = defaultdict(lambda: defaultdict(list))
        sizes = defaultdict(int)

        for entity_id, _blocking_name, norm_addr, country in records:
            sizes[country] += 1
            for tok in address_blocking_tokens(norm_addr, min_len=self.min_tok_len):
                raw[country][tok].append(entity_id)

        self._index     = {}
        self._idf       = {}
        self._stopwords = {}
        self._sizes     = dict(sizes)

        for country, tok_dict in raw.items():
            N      = sizes[country]
            thresh = max(int(N * self.max_freq), 200)
            stops  = frozenset(
                tok for tok, ids in tok_dict.items() if len(ids) > thresh
            )
            self._stopwords[country] = stops
            self._index[country] = {
                tok: ids for tok, ids in tok_dict.items() if tok not in stops
            }
            self._idf[country] = {
                tok: math.log((N + 1) / (len(ids) + 1)) + 1
                for tok, ids in tok_dict.items()
                if tok not in stops
            }
            if verbose:
                idf_vals = list(self._idf[country].values())
                mn, mx = (min(idf_vals), max(idf_vals)) if idf_vals else (0, 0)
                print(
                    f"  IDFAddressRetriever [{country}]: {N:>8,} records | "
                    f"{len(self._index[country]):>7,} tokens | "
                    f"IDF [{mn:.1f}, {mx:.1f}] (thresh={thresh:,})"
                )

    def query_scored(self, norm_addr: str, country: str) -> dict:
        """Return {entity_id: Σ IDF(shared_addr_tokens)}."""
        cidx  = self._index.get(country, {})
        cidf  = self._idf.get(country, {})
        stops = self._stopwords.get(country, frozenset())

        toks = [
            t for t in address_blocking_tokens(norm_addr, min_len=self.min_tok_len)
            if t not in stops
        ]
        if not toks:
            return {}

        scores = defaultdict(float)
        for tok in toks:
            idf_val = cidf.get(tok, 0.0)
            for eid in cidx.get(tok, []):
                scores[eid] += idf_val
        return dict(scores)

    def query(self, norm_addr: str, country: str, cap: int = None) -> set:
        scored = self.query_scored(norm_addr, country)
        if cap is None:
            return set(scored.keys())
        return _top_k(scored, cap)

    @property
    def idf(self):
        return self._idf


# ---------------------------------------------------------------------------
# IDFDigitRetriever
# ---------------------------------------------------------------------------

class IDFDigitRetriever:
    """
    Inverted index on digit sequences with IDF-weighted scoring.

    Street numbers and postal/PIN codes are highly distinctive; IDF weighting
    amplifies the signal from rare numeric identifiers vs. common ones like "12".

    Parameters
    ----------
    min_len  : minimum digit-sequence length to index (default 2).
    max_freq : high-frequency threshold per country.
    """

    def __init__(self, min_len: int = 2, max_freq: float = 0.001):
        self.min_len  = min_len
        self.max_freq = max_freq
        self._index   = {}
        self._idf     = {}
        self._sizes   = {}

    def build(self, records, verbose: bool = True):
        raw   = defaultdict(lambda: defaultdict(list))
        sizes = defaultdict(int)

        for entity_id, _blocking_name, norm_addr, country in records:
            sizes[country] += 1
            for dseq in digit_sequences(norm_addr, min_len=self.min_len):
                raw[country][dseq].append(entity_id)

        self._index = {}
        self._idf   = {}
        self._sizes = dict(sizes)

        for country, dseq_dict in raw.items():
            N      = sizes[country]
            thresh = max(int(N * self.max_freq), 500)
            self._index[country] = {
                dseq: ids for dseq, ids in dseq_dict.items() if len(ids) <= thresh
            }
            self._idf[country] = {
                dseq: math.log((N + 1) / (len(ids) + 1)) + 1
                for dseq, ids in dseq_dict.items()
                if len(ids) <= thresh
            }
            if verbose:
                filtered = sum(1 for ids in dseq_dict.values() if len(ids) > thresh)
                idf_vals = list(self._idf[country].values())
                mn, mx = (min(idf_vals), max(idf_vals)) if idf_vals else (0, 0)
                print(
                    f"  IDFDigitRetriever [{country}]: {N:>8,} records | "
                    f"{len(self._index[country]):>7,} digit-seqs | "
                    f"IDF [{mn:.1f}, {mx:.1f}] | {filtered} high-freq filtered"
                )

    def query_scored(self, norm_addr: str, country: str) -> dict:
        """Return {entity_id: Σ IDF(shared_digit_sequences)}."""
        cidx  = self._index.get(country, {})
        cidf  = self._idf.get(country, {})
        dseqs = digit_sequences(norm_addr, min_len=self.min_len)
        if not dseqs:
            return {}

        scores = defaultdict(float)
        for dseq in dseqs:
            idf_val = cidf.get(dseq, 0.0)
            for eid in cidx.get(dseq, []):
                scores[eid] += idf_val
        return dict(scores)

    def query(self, norm_addr: str, country: str, cap: int = None) -> set:
        scored = self.query_scored(norm_addr, country)
        if cap is None:
            return set(scored.keys())
        return _top_k(scored, cap)


# ---------------------------------------------------------------------------
# IDFCombinedRetriever
# ---------------------------------------------------------------------------

class IDFCombinedRetriever:
    """
    Weighted combination of IDF name, address, and digit retrieval.

    Score = w_name × name_idf_score + w_addr × addr_idf_score + w_digit × digit_idf_score

    Parameters
    ----------
    name_ret    : IDFNameRetriever (already built)
    addr_ret    : IDFAddressRetriever (already built)
    digit_ret   : IDFDigitRetriever (already built)
    w_name      : weight for name IDF score   (default 2.0 — matches Phase 1)
    w_addr      : weight for address IDF score (default 1.0)
    w_digit     : weight for digit IDF score  (default 2.0)
    """

    def __init__(
        self,
        name_ret:  IDFNameRetriever,
        addr_ret:  IDFAddressRetriever,
        digit_ret: IDFDigitRetriever,
        w_name:    float = 2.0,
        w_addr:    float = 1.0,
        w_digit:   float = 2.0,
    ):
        self.name_ret  = name_ret
        self.addr_ret  = addr_ret
        self.digit_ret = digit_ret
        self.w_name    = w_name
        self.w_addr    = w_addr
        self.w_digit   = w_digit

    def query_scored(
        self,
        blocking_name: str,
        norm_addr:     str,
        country:       str,
    ) -> dict:
        """Return {entity_id: combined_weighted_idf_score}."""
        ns  = self.name_ret.query_scored(blocking_name, country)
        as_ = self.addr_ret.query_scored(norm_addr, country)
        ds  = self.digit_ret.query_scored(norm_addr, country)

        combined = defaultdict(float)
        for eid, s in ns.items():
            combined[eid] += s * self.w_name
        for eid, s in as_.items():
            combined[eid] += s * self.w_addr
        for eid, s in ds.items():
            combined[eid] += s * self.w_digit
        return dict(combined)

    def query(
        self,
        blocking_name: str,
        norm_addr:     str,
        country:       str,
        cap: int = None,
    ) -> set:
        scored = self.query_scored(blocking_name, norm_addr, country)
        if cap is None:
            return set(scored.keys())
        return _top_k(scored, cap)

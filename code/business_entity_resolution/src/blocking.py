"""
blocking.py — Candidate-generation (blocking) strategies for entity resolution.

All blockers share a common query interface:
  blocker.query_scored(fields..., country) -> dict[str, float]
      Returns {entity_id: relevance_score} for all candidates.
      Score semantics differ per blocker (shared token count, prefix match, etc.)
      but are always non-negative and higher = more relevant.

  blocker.query(fields..., country, cap=None) -> set[str]
      Returns a set of candidate entity IDs, optionally capped at the top-K
      by relevance score.

Index construction:
  All blockers accept an iterable of (entity_id, blocking_name, norm_addr, country)
  tuples in their build() method and partition the index by country for efficiency.

High-frequency token filtering:
  Tokens appearing in more than max_freq fraction of corpus records (per country)
  are treated as stopwords and excluded from the index. This prevents high-recall
  but low-precision generic tokens (e.g. "india", "delhi", "new") from flooding
  candidate sets. The threshold is configurable; the reported stopword counts show
  how many tokens were filtered.
"""

import time
from collections import defaultdict

from normalize import (
    name_blocking_tokens,
    address_blocking_tokens,
    digit_sequences,
    name_prefix,
)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _top_k(scored: dict, cap: int) -> set:
    """Return the top-cap entity IDs by score (descending). Ties broken by ID."""
    if len(scored) <= cap:
        return set(scored.keys())
    return {eid for eid, _ in sorted(scored.items(), key=lambda x: -x[1])[:cap]}


# ---------------------------------------------------------------------------
# Individual blockers
# ---------------------------------------------------------------------------

class NameTokenBlocker:
    """
    Inverted index on name tokens (after blocking normalization).

    For each S1 query, retrieves all S2/S3 candidates that share at least one
    name token, scores them by number of shared tokens, and optionally caps
    the result set by score rank.

    Parameters
    ----------
    max_freq    : tokens appearing in > max_freq fraction of records (per country)
                  are treated as high-frequency stopwords.
    min_tok_len : minimum token length to index.
    """

    def __init__(self, max_freq: float = 0.0005, min_tok_len: int = 3):
        self.max_freq    = max_freq
        self.min_tok_len = min_tok_len
        self._index      = {}   # country -> {token: [entity_id, ...]}
        self._stopwords  = {}   # country -> frozenset of high-freq tokens
        self._sizes      = {}   # country -> corpus size

    # ------------------------------------------------------------------
    def build(self, records, verbose: bool = True):
        """
        Build the inverted index.

        Parameters
        ----------
        records : iterable of (entity_id, blocking_name, norm_addr, country)
        verbose : print per-country statistics after building
        """
        raw   = defaultdict(lambda: defaultdict(list))
        sizes = defaultdict(int)

        for entity_id, blocking_name, norm_addr, country in records:
            sizes[country] += 1
            for tok in name_blocking_tokens(blocking_name, min_len=self.min_tok_len):
                raw[country][tok].append(entity_id)

        self._index     = {}
        self._stopwords = {}
        self._sizes     = dict(sizes)

        for country, tok_dict in raw.items():
            n      = sizes[country]
            thresh = max(int(n * self.max_freq), 200)
            stops  = frozenset(tok for tok, ids in tok_dict.items() if len(ids) > thresh)
            self._stopwords[country] = stops
            self._index[country]     = {
                tok: ids for tok, ids in tok_dict.items() if tok not in stops
            }
            if verbose:
                print(f"  NameTokenBlocker [{country}]: {n:>8,} records | "
                      f"{len(self._index[country]):>7,} tokens kept | "
                      f"{len(stops):>5} stopwords (thresh={thresh:,})")

    # ------------------------------------------------------------------
    def query_scored(self, blocking_name: str, country: str) -> dict:
        """Return {entity_id: n_shared_tokens}."""
        cidx  = self._index.get(country, {})
        stops = self._stopwords.get(country, frozenset())
        toks  = [
            t for t in name_blocking_tokens(blocking_name, min_len=self.min_tok_len)
            if t not in stops
        ]
        if not toks:
            return {}
        counts = defaultdict(int)
        for tok in toks:
            for eid in cidx.get(tok, []):
                counts[eid] += 1
        return dict(counts)

    def query(self, blocking_name: str, country: str, cap: int = None) -> set:
        scored = self.query_scored(blocking_name, country)
        if cap is None:
            return set(scored.keys())
        return _top_k(scored, cap)

    @property
    def stopwords(self):
        return self._stopwords


class AddressTokenBlocker:
    """
    Inverted index on address tokens (4+ chars, excluding address stopwords).

    Primary rescue path for cross-script pairs (English S1 ↔ Devanagari S2/S3)
    where name tokens share zero overlap. Discriminating address words (city names,
    locality names, distinct street names) are indexed here.

    Parameters
    ----------
    max_freq    : high-frequency threshold (fraction of per-country corpus).
                  Set lower than NameTokenBlocker because address tokens like
                  "delhi", "mumbai", "chicago" are legitimately common but far
                  less discriminating than uncommon ones.
    min_tok_len : minimum token length (default 4 avoids 3-char abbreviations).
    """

    def __init__(self, max_freq: float = 0.0003, min_tok_len: int = 4):
        self.max_freq    = max_freq
        self.min_tok_len = min_tok_len
        self._index      = {}
        self._stopwords  = {}
        self._sizes      = {}

    def build(self, records, verbose: bool = True):
        raw   = defaultdict(lambda: defaultdict(list))
        sizes = defaultdict(int)

        for entity_id, blocking_name, norm_addr, country in records:
            sizes[country] += 1
            for tok in address_blocking_tokens(norm_addr, min_len=self.min_tok_len):
                raw[country][tok].append(entity_id)

        self._index     = {}
        self._stopwords = {}
        self._sizes     = dict(sizes)

        for country, tok_dict in raw.items():
            n      = sizes[country]
            thresh = max(int(n * self.max_freq), 200)
            stops  = frozenset(tok for tok, ids in tok_dict.items() if len(ids) > thresh)
            self._stopwords[country] = stops
            self._index[country]     = {
                tok: ids for tok, ids in tok_dict.items() if tok not in stops
            }
            if verbose:
                print(f"  AddressTokenBlocker [{country}]: {n:>8,} records | "
                      f"{len(self._index[country]):>7,} tokens kept | "
                      f"{len(stops):>5} stopwords (thresh={thresh:,})")

    def query_scored(self, norm_addr: str, country: str) -> dict:
        """Return {entity_id: n_shared_addr_tokens}."""
        cidx  = self._index.get(country, {})
        stops = self._stopwords.get(country, frozenset())
        toks  = [
            t for t in address_blocking_tokens(norm_addr, min_len=self.min_tok_len)
            if t not in stops
        ]
        if not toks:
            return {}
        counts = defaultdict(int)
        for tok in toks:
            for eid in cidx.get(tok, []):
                counts[eid] += 1
        return dict(counts)

    def query(self, norm_addr: str, country: str, cap: int = None) -> set:
        scored = self.query_scored(norm_addr, country)
        if cap is None:
            return set(scored.keys())
        return _top_k(scored, cap)


class DigitBlocker:
    """
    Inverted index on digit sequences found in addresses.

    Street numbers and postal/PIN codes are highly distinctive.  A match on
    even a single 4-digit number strongly constrains the candidate set.

    High-frequency digit sequences (e.g. "2024", ambiguous 2-digit numbers)
    are capped at a fixed threshold.

    Parameters
    ----------
    min_len  : minimum digit-sequence length to index (default 2).
    max_freq : high-frequency threshold (fraction of corpus per country).
    """

    def __init__(self, min_len: int = 2, max_freq: float = 0.001):
        self.min_len  = min_len
        self.max_freq = max_freq
        self._index   = {}
        self._sizes   = {}

    def build(self, records, verbose: bool = True):
        raw   = defaultdict(lambda: defaultdict(list))
        sizes = defaultdict(int)

        for entity_id, blocking_name, norm_addr, country in records:
            sizes[country] += 1
            for dseq in digit_sequences(norm_addr, min_len=self.min_len):
                raw[country][dseq].append(entity_id)

        self._index = {}
        self._sizes = dict(sizes)

        for country, dseq_dict in raw.items():
            n      = sizes[country]
            thresh = max(int(n * self.max_freq), 500)
            self._index[country] = {
                dseq: ids for dseq, ids in dseq_dict.items() if len(ids) <= thresh
            }
            if verbose:
                filtered = sum(1 for ids in dseq_dict.values() if len(ids) > thresh)
                print(f"  DigitBlocker [{country}]: {n:>8,} records | "
                      f"{len(self._index[country]):>7,} digit-seqs kept | "
                      f"{filtered:>5} high-freq filtered (thresh={thresh:,})")

    def query_scored(self, norm_addr: str, country: str) -> dict:
        """Return {entity_id: n_shared_digit_sequences}."""
        cidx  = self._index.get(country, {})
        dseqs = digit_sequences(norm_addr, min_len=self.min_len)
        if not dseqs:
            return {}
        counts = defaultdict(int)
        for dseq in dseqs:
            for eid in cidx.get(dseq, []):
                counts[eid] += 1
        return dict(counts)

    def query(self, norm_addr: str, country: str, cap: int = None) -> set:
        scored = self.query_scored(norm_addr, country)
        if cap is None:
            return set(scored.keys())
        return _top_k(scored, cap)


class PrefixBlocker:
    """
    Exact prefix blocking on blocking-normalized names.

    Generates candidates whose blocking name starts with the same first
    `prefix_len` characters as the query. Very fast O(1) lookup; high
    precision but misses name variants with different spellings.

    Parameters
    ----------
    prefix_len : number of characters to use as key (default 4).
    """

    def __init__(self, prefix_len: int = 4):
        self.prefix_len = prefix_len
        self._index     = {}   # country -> {prefix: [entity_id, ...]}
        self._sizes     = {}

    def build(self, records, verbose: bool = True):
        raw   = defaultdict(lambda: defaultdict(list))
        sizes = defaultdict(int)

        for entity_id, blocking_name, norm_addr, country in records:
            sizes[country] += 1
            pfx = name_prefix(blocking_name, self.prefix_len)
            if pfx:
                raw[country][pfx].append(entity_id)

        self._index = dict(raw)
        self._sizes = dict(sizes)

        if verbose:
            for country in self._index:
                n_pfx = len(self._index[country])
                print(f"  PrefixBlocker[{self.prefix_len}] [{country}]: "
                      f"{self._sizes[country]:>8,} records | "
                      f"{n_pfx:>7,} unique prefixes")

    def query_scored(self, blocking_name: str, country: str) -> dict:
        pfx = name_prefix(blocking_name, self.prefix_len)
        if not pfx:
            return {}
        return {eid: 1 for eid in self._index.get(country, {}).get(pfx, [])}

    def query(self, blocking_name: str, country: str, cap: int = None) -> set:
        scored = self.query_scored(blocking_name, country)
        if cap is None:
            return set(scored.keys())
        return _top_k(scored, cap)


# ---------------------------------------------------------------------------
# Combined blocker
# ---------------------------------------------------------------------------

class CombinedBlocker:
    """
    Union of NameToken, AddressToken, and Digit blockers with weighted scoring.

    Score = name_score × w_name + addr_score × w_addr + digit_score × w_digit

    Entities with both name AND address/digit signal rank higher than those
    with only one signal type, which improves precision when capping.

    Parameters
    ----------
    name_blocker  : NameTokenBlocker instance (already built)
    addr_blocker  : AddressTokenBlocker instance (already built)
    digit_blocker : DigitBlocker instance (already built)
    w_name        : weight for name token score  (default 2.0)
    w_addr        : weight for address token score (default 1.0)
    w_digit       : weight for digit sequence score (default 2.0)
    """

    def __init__(
        self,
        name_blocker:  NameTokenBlocker,
        addr_blocker:  AddressTokenBlocker,
        digit_blocker: DigitBlocker,
        w_name:  float = 2.0,
        w_addr:  float = 1.0,
        w_digit: float = 2.0,
    ):
        self.name_blocker  = name_blocker
        self.addr_blocker  = addr_blocker
        self.digit_blocker = digit_blocker
        self.w_name        = w_name
        self.w_addr        = w_addr
        self.w_digit       = w_digit

    def query_scored(
        self,
        blocking_name: str,
        norm_addr:     str,
        country:       str,
    ) -> dict:
        """Return {entity_id: combined_weighted_score}."""
        ns = self.name_blocker.query_scored(blocking_name, country)
        as_ = self.addr_blocker.query_scored(norm_addr, country)
        ds  = self.digit_blocker.query_scored(norm_addr, country)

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


class NameAddrCombinedBlocker:
    """Name + Address without digit (useful for entities with no address digits)."""

    def __init__(
        self,
        name_blocker: NameTokenBlocker,
        addr_blocker: AddressTokenBlocker,
        w_name: float = 2.0,
        w_addr: float = 1.0,
    ):
        self.name_blocker = name_blocker
        self.addr_blocker = addr_blocker
        self.w_name = w_name
        self.w_addr = w_addr

    def query_scored(self, blocking_name: str, norm_addr: str, country: str) -> dict:
        ns  = self.name_blocker.query_scored(blocking_name, country)
        as_ = self.addr_blocker.query_scored(norm_addr, country)
        combined = defaultdict(float)
        for eid, s in ns.items():
            combined[eid] += s * self.w_name
        for eid, s in as_.items():
            combined[eid] += s * self.w_addr
        return dict(combined)

    def query(self, blocking_name: str, norm_addr: str, country: str,
              cap: int = None) -> set:
        scored = self.query_scored(blocking_name, norm_addr, country)
        if cap is None:
            return set(scored.keys())
        return _top_k(scored, cap)

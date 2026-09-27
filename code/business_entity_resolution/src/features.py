"""
features.py — Pairwise feature engineering for entity matching.

Computes rich numeric features for a (S1, S2/S3) candidate pair using only
the supplied fields: business_name and business_address. No external data.

Feature groups:
  NAME (0-14)    : character n-gram Jaccard, token Jaccard, IDF-weighted overlap,
                   length ratios, prefix match, script compatibility
  ADDRESS (15-24): character n-gram Jaccard, token Jaccard, IDF-weighted overlap,
                   digit Jaccard, length ratios, missing-address indicators
  CROSS (25-26)  : name→address token overlap
  META  (27-35)  : country match, source, retrieval score, rank, pool size,
                   IDF component scores, interaction feature
"""

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from normalize import (
    normalize_name,
    normalize_address,
    name_blocking_tokens,
    address_blocking_tokens,
    digit_sequences,
    has_indic,
)

# ---------------------------------------------------------------------------
# Feature registry
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    # Name (0-14)
    'name_exact',               # 0
    'name_block_exact',         # 1
    'name_char2_jac',           # 2
    'name_char3_jac',           # 3
    'name_tok_jac',             # 4
    'name_block_tok_jac',       # 5
    'name_idf_jac',             # 6
    'name_common_toks',         # 7
    'name_len_diff_norm',       # 8
    'name_len_ratio',           # 9
    'name_prefix4_match',       # 10
    'name_is_indic_s1',         # 11
    'name_is_indic_s23',        # 12
    'name_both_indic',          # 13
    'name_script_compat',       # 14
    # Address (15-24)
    'addr_exact',               # 15
    'addr_char3_jac',           # 16
    'addr_tok_jac',             # 17
    'addr_idf_jac',             # 18
    'addr_common_toks',         # 19
    'addr_digit_jac',           # 20
    'addr_len_diff_norm',       # 21
    'addr_len_ratio',           # 22
    's1_addr_empty',            # 23
    's23_addr_empty',           # 24
    # Cross-field (25-26)
    'name_tok_in_addr_s23',     # 25
    'addr_tok_in_name_s23',     # 26
    # Metadata (27-35)
    'country_match',            # 27
    'source_is_s3',             # 28
    'retrieval_score_norm',     # 29
    'cand_rank_norm',           # 30
    'pool_size_log',            # 31
    'name_idf_comp_norm',       # 32
    'addr_idf_comp_norm',       # 33
    'digit_idf_comp_norm',      # 34
    'name_jac_x_rank',          # 35 — interaction
]

N_FEATURES = len(FEATURE_NAMES)
assert N_FEATURES == 36, f"Expected 36 features, got {N_FEATURES}"


# ---------------------------------------------------------------------------
# Entity token cache
# ---------------------------------------------------------------------------

@dataclass
class EntityTokens:
    """Pre-computed tokenizations for one entity. Built once; queried per pair."""
    norm_name:  str
    block_name: str
    norm_addr:  str
    country:    str
    is_indic:   bool
    name_toks:  frozenset  # tokens from norm_name (min_len=2)
    block_toks: frozenset  # tokens from block_name (min_len=2)
    addr_toks:  frozenset  # address_blocking_tokens(norm_addr, min_len=3)
    digits:     frozenset  # digit_sequences
    name_bi:    frozenset  # char 2-grams of norm_name (no spaces)
    name_tri:   frozenset  # char 3-grams of norm_name (no spaces)
    addr_tri:   frozenset  # char 3-grams of norm_addr (no spaces)


def build_entity_tokens(norm_name: str, block_name: str,
                         norm_addr: str, country: str) -> EntityTokens:
    """Build EntityTokens from already-normalized fields."""
    is_ind = has_indic(norm_name)
    ntoks  = frozenset(name_blocking_tokens(norm_name,  min_len=2))
    btoks  = frozenset(name_blocking_tokens(block_name, min_len=2))
    atoks  = frozenset(address_blocking_tokens(norm_addr, min_len=3))
    digs   = frozenset(digit_sequences(norm_addr, min_len=2))
    ns     = norm_name.replace(' ', '')
    as_    = norm_addr.replace(' ', '')
    nbi    = _make_ngrams(ns, 2)
    ntri   = _make_ngrams(ns, 3)
    atri   = _make_ngrams(as_, 3)
    return EntityTokens(
        norm_name=norm_name, block_name=block_name, norm_addr=norm_addr,
        country=country, is_indic=is_ind,
        name_toks=ntoks, block_toks=btoks,
        addr_toks=atoks, digits=digs,
        name_bi=nbi, name_tri=ntri, addr_tri=atri,
    )


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _make_ngrams(s: str, n: int) -> frozenset:
    """All character n-grams of s."""
    if len(s) < n:
        return frozenset((s,)) if s else frozenset()
    return frozenset(s[i:i+n] for i in range(len(s) - n + 1))


def _jaccard(a: frozenset, b: frozenset) -> float:
    """Jaccard similarity of two frozensets. Empty-empty = 1.0."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _idf_jaccard(a_toks: frozenset, b_toks: frozenset, idf: dict) -> float:
    """
    IDF-weighted Jaccard similarity of token sets.

    Weight of each token = IDF(token); unknown tokens default to 1.0.
    Score = Σ IDF(shared) / Σ IDF(union).
    """
    if not a_toks and not b_toks:
        return 1.0
    if not a_toks or not b_toks:
        return 0.0
    shared = a_toks & b_toks
    union  = a_toks | b_toks
    w_s = sum(idf.get(t, 1.0) for t in shared)
    w_u = sum(idf.get(t, 1.0) for t in union)
    return w_s / w_u if w_u > 0 else 0.0


# ---------------------------------------------------------------------------
# Core feature computation
# ---------------------------------------------------------------------------

def compute_pair_features(
    s1:  EntityTokens,
    s23: EntityTokens,
    idf_name:  dict,   # {token: float} for this country
    idf_addr:  dict,   # {token: float} for this country
    retrieval_score:  float = 0.0,
    rank:             int   = 1,
    pool_size:        int   = 1,
    name_score:       float = 0.0,
    addr_score:       float = 0.0,
    digit_score:      float = 0.0,
    pool_max_score:   float = 1.0,
    pool_max_name:    float = 1.0,
    pool_max_addr:    float = 1.0,
    pool_max_digit:   float = 1.0,
    source_is_s3:     bool  = False,
) -> np.ndarray:
    """
    Compute the 36-dimensional feature vector for one (S1, S2/S3) candidate pair.

    All features are normalized to [0, 1] or are log-scaled floats.
    Missing/empty strings produce 0.0 for similarity features.
    """
    f = np.zeros(N_FEATURES, dtype=np.float32)

    # ----- Name features (0-14) -----
    f[0]  = float(s1.norm_name  == s23.norm_name  and s1.norm_name  != '')
    f[1]  = float(s1.block_name == s23.block_name and s1.block_name != '')
    f[2]  = _jaccard(s1.name_bi,    s23.name_bi)
    f[3]  = _jaccard(s1.name_tri,   s23.name_tri)
    f[4]  = _jaccard(s1.name_toks,  s23.name_toks)
    f[5]  = _jaccard(s1.block_toks, s23.block_toks)
    f[6]  = _idf_jaccard(s1.name_toks, s23.name_toks, idf_name)
    f[7]  = float(len(s1.name_toks & s23.name_toks))
    l1,  l2  = len(s1.norm_name),  len(s23.norm_name)
    mx       = max(l1, l2)
    f[8]  = abs(l1 - l2) / (mx + 1)
    f[9]  = min(l1, l2) / (mx + 1) if mx > 0 else 1.0
    f[10] = float(
        s1.block_name[:4] == s23.block_name[:4] and s1.block_name != ''
    )
    f[11] = float(s1.is_indic)
    f[12] = float(s23.is_indic)
    f[13] = float(s1.is_indic and s23.is_indic)
    f[14] = float(s1.is_indic == s23.is_indic)   # same script family

    # ----- Address features (15-24) -----
    f[15] = float(s1.norm_addr == s23.norm_addr and s1.norm_addr != '')
    f[16] = _jaccard(s1.addr_tri,  s23.addr_tri)
    f[17] = _jaccard(s1.addr_toks, s23.addr_toks)
    f[18] = _idf_jaccard(s1.addr_toks, s23.addr_toks, idf_addr)
    f[19] = float(len(s1.addr_toks & s23.addr_toks))
    f[20] = _jaccard(s1.digits, s23.digits)
    la1, la2 = len(s1.norm_addr), len(s23.norm_addr)
    mxa      = max(la1, la2)
    f[21] = abs(la1 - la2) / (mxa + 1)
    f[22] = min(la1, la2) / (mxa + 1) if mxa > 0 else 1.0
    f[23] = float(s1.norm_addr  == '')
    f[24] = float(s23.norm_addr == '')

    # ----- Cross-field (25-26) -----
    if s1.name_toks and s23.addr_toks:
        f[25] = len(s1.name_toks & s23.addr_toks) / len(s1.name_toks)
    if s1.addr_toks and s23.name_toks:
        f[26] = len(s1.addr_toks & s23.name_toks) / len(s1.addr_toks)

    # ----- Metadata (27-35) -----
    f[27] = float(s1.country == s23.country)
    f[28] = float(source_is_s3)
    f[29] = retrieval_score / (pool_max_score  + 1e-9)
    f[30] = (rank - 1) / max(pool_size - 1, 1)        # 0=top, 1=bottom
    f[31] = math.log(pool_size + 1)
    f[32] = name_score   / (pool_max_name  + 1e-9)
    f[33] = addr_score   / (pool_max_addr  + 1e-9)
    f[34] = digit_score  / (pool_max_digit + 1e-9)
    f[35] = f[3] * (1.0 - f[30])                      # char3_jac × (1 - rank_norm)

    return f

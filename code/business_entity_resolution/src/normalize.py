"""
normalize.py — Deterministic text normalization for business entity resolution.

Two layers:
  - Full normalization  : used for feature computation (preserves as much info as
                          possible while making comparison tractable).
  - Blocking normalization: additional stripping of legal/structural suffix words
                          so that "ABC Corp" and "ABC Corporation" share the same
                          blocking tokens. Applied ONLY for index keys; features
                          always use full normalization.

Devanagari and all major Indic script characters (U+0900–U+0D7F) are preserved.
"""

import re
import unicodedata

# ---------------------------------------------------------------------------
# Unicode ranges for major Indic scripts (preserved through normalization)
# ---------------------------------------------------------------------------
_INDIC_RANGE = r'ऀ-ൿ'  # Devanagari through Malayalam
_INDIC_RE    = re.compile(rf'[{_INDIC_RANGE}]')

# ---------------------------------------------------------------------------
# Legal / structural entity-type words stripped for blocking keys ONLY.
# Deliberately conservative: only unambiguous legal designators, NOT
# business-type descriptors (Services, Trading, Industries, etc.) which can
# distinguish otherwise similar names.
# ---------------------------------------------------------------------------
_LEGAL_STRIP = frozenset({
    # English
    "inc", "incorporated", "incorporation",
    "corp", "corporation", "corporations",
    "llc", "llp", "lp", "pllc",
    "ltd", "limited",
    "pvt", "private",
    # French legal forms
    "sarl", "sas", "sci", "snc", "eurl",
    # Structural noise tokens
    "the",
})

# ---------------------------------------------------------------------------
# Noise characters that prefix/suffix business names in S2/S3
# (patterns like "-- Holloway Peak Inc", "<< Team Ecole")
# ---------------------------------------------------------------------------
_NOISE_PREFIX_RE = re.compile(r'^[\-<>!@#$%^&*()\[\]{}/\\~`\'"*_+=| ]+')
_NOISE_SUFFIX_RE = re.compile(r'[\-<>!@#$%^&*()\[\]{}/\\~`\'"*_+=| ]+$')

# URL-like extensions found in S3 business names ("rivetindustries.com")
_URL_EXT_RE = re.compile(
    r'\.(?:com|co|in|org|net|fr|uk|us|ca|au|io|biz|info|gov|edu)\b',
    re.IGNORECASE,
)

# Replace everything that is not: alphanumeric (\w), whitespace (\s), Indic chars
_STRIP_PUNCT_RE = re.compile(rf'[^\w\s{_INDIC_RANGE}]')

# ---------------------------------------------------------------------------
# Address token stopwords — generic location/direction words that appear in
# thousands of records and add noise without discriminating power.
# Filtered ONLY during address-token blocking, NOT for feature computation.
# ---------------------------------------------------------------------------
_ADDR_STOP = frozenset({
    # US street-type abbreviations and full forms
    "st", "ave", "rd", "dr", "blvd", "ln", "ct", "pl", "sq", "hwy", "pkwy",
    "street", "avenue", "road", "drive", "boulevard", "lane", "court",
    "place", "square", "highway", "parkway", "way", "ter", "terrace",
    # Unit/floor designators
    "fl", "flr", "floor", "ste", "suite", "unit", "apt", "room", "rm",
    # Cardinal directions
    "north", "south", "east", "west", "ne", "nw", "se", "sw",
    # Generic India address words (left to frequency filtering for most;
    # these are the clearest stopwords with near-zero discriminating power)
    "near", "opp", "opposite", "behind", "above", "next",
    # Number indicators (precede actual numbers)
    "no", "num", "number",
    # Building / complex descriptors
    "building", "bldg",
    "flat",
})


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def _safe_str(s) -> str:
    """Return str(s) stripped, or '' for None/NaN/empty."""
    if s is None:
        return ''
    if isinstance(s, float):
        # NaN check: NaN != NaN
        return '' if s != s else str(int(s)) if s == int(s) else str(s)
    v = str(s).strip()
    return '' if v.lower() in ('nan', 'none', '') else v


# ---------------------------------------------------------------------------
# Public normalization functions
# ---------------------------------------------------------------------------

def normalize_name(s, for_blocking: bool = False) -> str:
    """
    Normalize a business name.

    Steps applied in order:
      1. Null / empty guard
      2. Strip leading/trailing noise characters (--  <<  >>  etc.)
      3. Remove URL-like extensions  (.com  .in  .fr …)
      4. Unicode NFKD normalization  (é→e, ü→u; Indic chars unchanged)
      5. Lowercase
      6. Replace non-alphanumeric, non-Indic chars with space
      7. Collapse whitespace

    When for_blocking=True, additionally:
      8. Remove standalone legal entity-type tokens (inc, ltd, llc, pvt …)
         so name variants share the same blocking tokens.

    Parameters
    ----------
    s            : raw business name (str, float/NaN, or None)
    for_blocking : strip legal suffix words for blocking keys

    Returns
    -------
    Normalized string; '' when input is null/empty.
    """
    s = _safe_str(s)
    if not s:
        return ''

    # Step 2 – strip noisy prefix/suffix chars
    s = _NOISE_PREFIX_RE.sub('', s)
    s = _NOISE_SUFFIX_RE.sub('', s)
    if not s:
        return ''

    # Step 3 – remove URL extensions
    s = _URL_EXT_RE.sub('', s)

    # Step 4 – Unicode NFKD (Latin accents decomposed → ASCII; Indic unaffected)
    s = unicodedata.normalize('NFKD', s)

    # Step 5 – lowercase
    s = s.lower()

    # Step 6 – replace punctuation with space
    s = _STRIP_PUNCT_RE.sub(' ', s)

    # Step 7 – collapse whitespace
    s = ' '.join(s.split())

    # Step 8 – optionally strip legal suffix words
    if for_blocking and s:
        tokens = [t for t in s.split() if t not in _LEGAL_STRIP and len(t) > 1]
        s = ' '.join(tokens)

    return s


def normalize_address(s) -> str:
    """
    Normalize a business address.

    Conservative normalization: lowercase, strip punctuation, collapse
    whitespace. Does NOT attempt abbreviation expansion (Rd ↔ Road, etc.)
    to avoid incorrect substitutions across mixed-format sources.

    Parameters
    ----------
    s : raw address (str, float/NaN, or None)
    """
    s = _safe_str(s)
    if not s:
        return ''
    s = s.lower()
    s = _STRIP_PUNCT_RE.sub(' ', s)
    return ' '.join(s.split())


# ---------------------------------------------------------------------------
# Token extraction helpers (used by blocking.py)
# ---------------------------------------------------------------------------

def name_blocking_tokens(blocking_name: str, min_len: int = 3) -> list:
    """
    Extract meaningful tokens from a blocking-normalized name.

    Filters:
    - Tokens shorter than min_len
    - Tokens in _LEGAL_STRIP (in case for_blocking was not applied upstream)
    """
    return [
        t for t in blocking_name.split()
        if len(t) >= min_len and t not in _LEGAL_STRIP
    ]


def address_blocking_tokens(norm_addr: str, min_len: int = 4) -> list:
    """
    Extract meaningful address tokens for blocking.

    Filters:
    - Tokens shorter than min_len
    - Common address stopwords (_ADDR_STOP)
    """
    return [
        t for t in norm_addr.split()
        if len(t) >= min_len and t not in _ADDR_STOP
    ]


def digit_sequences(s, min_len: int = 2) -> list:
    """
    Extract all digit sequences of length >= min_len from a string.

    Street numbers, PIN codes, and postal codes are highly discriminating
    blocking signals.
    """
    if not s:
        return []
    return re.findall(rf'\d{{{min_len},}}', str(s))


def name_prefix(blocking_name: str, length: int = 4) -> str:
    """First `length` characters of a blocking-normalized name."""
    return blocking_name[:length] if blocking_name else ''


def has_indic(s) -> bool:
    """True if s contains characters from a major Indic script."""
    if not s:
        return False
    return bool(_INDIC_RE.search(str(s)))

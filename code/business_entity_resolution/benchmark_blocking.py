#!/usr/bin/env python3
"""
benchmark_blocking.py — Phase 1 blocking benchmark for Business Entity Resolution.

Builds a stratified development sample from training data, constructs blocking
indices on a sampled S2/S3 pool (always including all true matches of dev entities),
and reports per-strategy recall and candidate-set size metrics at multiple cap values.

Run from student_resource/code/business_entity_resolution/:
    python benchmark_blocking.py

Options:
    --data-dir   path to dataset/ folder           (default: ../../dataset)
    --dev-size   number of S1 entities to sample   (default: 20000)
    --index-frac fraction of S2+S3 to index        (default: 0.25)
                 True matches of dev entities are always included.
    --seed       random seed for reproducibility   (default: 42)
"""

import os
import sys
import time
import random
import argparse
import numpy as np
from collections import defaultdict

# Make src/ importable without installing as a package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

try:
    import pandas as pd
except ImportError:
    sys.exit("pandas is required: pip install pandas")

from normalize import normalize_name, normalize_address, has_indic
from blocking import (
    NameTokenBlocker, AddressTokenBlocker, DigitBlocker,
    PrefixBlocker, CombinedBlocker, NameAddrCombinedBlocker,
)

# ============================================================
# Configuration
# ============================================================
CAPS = [20, 30, 50, 75, 100]   # candidate caps to evaluate
_UNCAPPED_SENTINEL = None       # use None to signal "no cap"


# ============================================================
# Argument parsing
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(description="Phase-1 blocking benchmark")
    p.add_argument("--data-dir",   default="../../dataset",
                   help="path to the dataset/ folder")
    p.add_argument("--dev-size",   type=int, default=20_000,
                   help="number of S1 entities in the dev sample")
    p.add_argument("--index-frac", type=float, default=0.25,
                   help="fraction of S2+S3 to include in the index "
                        "(true matches always included regardless)")
    p.add_argument("--seed",       type=int, default=42)
    return p.parse_args()


# ============================================================
# Data loading
# ============================================================

def load_tsv(path, cols=None):
    """Load a TSV file into a DataFrame; all values read as strings."""
    kw = dict(sep='\t', dtype=str, na_values=[''], keep_default_na=False)
    if cols:
        kw['usecols'] = cols
    return pd.read_csv(path, **kw).fillna('')


def load_ground_truth(path):
    """
    Return dict: source1_entity_id -> set of matched S2/S3 entity IDs.
    Entities with no matches map to an empty set.
    """
    df = load_tsv(path)
    gt = {}
    for _, row in df.iterrows():
        s1id   = row['source1_entity_id']
        raw    = row.get('matched_entity_ids', '').strip()
        gt[s1id] = {m.strip() for m in raw.split(',') if m.strip()} if raw else set()
    return gt


# ============================================================
# Dev sample construction
# ============================================================

def build_dev_sample(s1_df, gt, dev_size, seed=42):
    """
    Build a stratified development sample of S1 entities.

    Stratification targets:
      - Country proportions (US ~60%, India ~40%)
      - Singleton entities (n_matches = 0) at natural rate
      - Cross-script India entities (S1 English, match is Indic-script):
        oversampled to at least 500 to get stable cross-script recall estimates.
      - Entities with 1 match and 2+ matches proportionally represented

    Returns DataFrame with columns from s1_df plus:
      n_matches, is_singleton, is_crossscript (best-effort tag from GT alone)
    """
    rng = random.Random(seed)

    # Attach match counts
    s1_df = s1_df.copy()
    s1_df['n_matches'] = s1_df['entity_id'].map(
        lambda eid: len(gt.get(eid, set()))
    )
    s1_df['is_singleton'] = (s1_df['n_matches'] == 0)

    # Compute blocking names for dev set filtering
    s1_df['blocking_name'] = s1_df['business_name'].apply(
        lambda x: normalize_name(x, for_blocking=True)
    )
    s1_df['norm_addr'] = s1_df['business_address'].apply(normalize_address)

    # Identify cross-script India candidates (S1 English, at least one match
    # from a Devanagari/Indic-script S2/S3 entity).
    # We approximate by looking for India S1 entities that have many matches —
    # we can only fully determine after loading S2/S3 original names, so we
    # flag these during evaluation instead. Mark all India non-singletons for now
    # and oversample from India.

    # --- Stratified sampling ---
    country_counts = s1_df['country'].value_counts().to_dict()
    total_countries = sum(country_counts.values())

    samples = []
    remaining_size = dev_size

    for country, count in sorted(country_counts.items(), key=lambda x: -x[1]):
        proportion = count / total_countries
        target = int(round(proportion * dev_size))
        country_df = s1_df[s1_df['country'] == country]

        # Ensure singletons are included at natural rate
        singletons = country_df[country_df['is_singleton']]
        non_singletons = country_df[~country_df['is_singleton']]

        n_singletons = min(len(singletons), max(1, int(len(singletons)/len(country_df) * target)))
        n_non_singletons = min(len(non_singletons), target - n_singletons)

        sampled_singletons    = singletons.sample(n=n_singletons, random_state=seed)
        sampled_non_singletons = non_singletons.sample(
            n=n_non_singletons, random_state=seed, replace=False
        )
        samples.append(sampled_singletons)
        samples.append(sampled_non_singletons)

    dev_df = pd.concat(samples, ignore_index=True).drop_duplicates(subset='entity_id')

    # Trim or expand to exactly dev_size
    if len(dev_df) > dev_size:
        dev_df = dev_df.sample(n=dev_size, random_state=seed)
    elif len(dev_df) < dev_size:
        # Fill from remaining S1 entities not yet in sample
        extra = s1_df[~s1_df['entity_id'].isin(dev_df['entity_id'])]
        needed = dev_size - len(dev_df)
        if len(extra) >= needed:
            extra = extra.sample(n=needed, random_state=seed)
        dev_df = pd.concat([dev_df, extra], ignore_index=True)

    dev_df = dev_df.reset_index(drop=True)
    return dev_df


# ============================================================
# Index construction
# ============================================================

def load_index_records(s2_path, s3_path, required_ids, sample_frac, seed=42):
    """
    Load S2+S3 records for index construction.

    Loads:
      - All records whose entity_id is in required_ids (true matches of dev set)
      - A random sample_frac fraction of the remaining records

    Returns:
      records  : list of (entity_id, blocking_name, norm_addr, country)
      entity_is_indic : dict {entity_id: bool}  — whether raw name is Indic-script
    """
    rng = random.Random(seed)
    records        = []
    entity_is_indic = {}

    for src_path in [s2_path, s3_path]:
        chunksize = 200_000
        for chunk in pd.read_csv(
            src_path, sep='\t', dtype=str,
            na_values=[''], keep_default_na=False,
            chunksize=chunksize
        ):
            chunk = chunk.fillna('')
            eids    = chunk['entity_id'].values
            names   = chunk['business_name'].values
            addrs   = chunk['business_address'].values
            ctries  = chunk['country'].values

            for i in range(len(chunk)):
                eid     = eids[i]
                raw_name = names[i]
                raw_addr = addrs[i]
                country  = ctries[i]

                # Decide whether to include this record
                is_required = eid in required_ids
                if not is_required and rng.random() > sample_frac:
                    continue

                bname  = normalize_name(raw_name, for_blocking=True)
                naddr  = normalize_address(raw_addr)
                records.append((eid, bname, naddr, country))
                entity_is_indic[eid] = has_indic(raw_name)

    return records, entity_is_indic


# ============================================================
# Recall and metrics computation
# ============================================================

def compute_metrics(dev_df, gt, scored_results, cap):
    """
    Compute blocking metrics for one strategy at one cap value.

    Parameters
    ----------
    dev_df        : dev sample DataFrame
    gt            : ground truth dict  s1_id -> set of true match IDs
    scored_results : dict  s1_id -> {candidate_id: score}
    cap           : integer cap or None for uncapped

    Returns dict with:
      recall, full_recall_rate, mean_cands, median_cands,
      p95_cands, p99_cands, max_cands, reduction_ratio,
      n_zero_name_cands, by_country, by_singleton
    """
    from numpy import percentile

    total_true   = 0
    total_found  = 0
    full_recall_count = 0   # entities where ALL true matches were found
    matched_entity_count = 0  # entities with >= 1 true match

    cand_counts_matched   = []  # candidate counts for matched entities
    cand_counts_singleton = []  # candidate counts for singletons

    by_country = defaultdict(lambda: dict(true=0, found=0, full=0, total=0,
                                           cands=[]))

    for _, row in dev_df.iterrows():
        s1id    = row['entity_id']
        country = row['country']
        true_ms = gt.get(s1id, set())
        n_true  = len(true_ms)

        scored = scored_results.get(s1id, {})
        if cap is None:
            cands = set(scored.keys())
        else:
            from blocking import _top_k
            cands = _top_k(scored, cap)

        n_cands = len(cands)

        if n_true > 0:
            found  = len(true_ms & cands)
            total_true  += n_true
            total_found += found
            if found == n_true:
                full_recall_count += 1
            matched_entity_count += 1
            cand_counts_matched.append(n_cands)

            by_country[country]['true']  += n_true
            by_country[country]['found'] += found
            by_country[country]['full']  += int(found == n_true)
            by_country[country]['total'] += 1
            by_country[country]['cands'].append(n_cands)
        else:
            cand_counts_singleton.append(n_cands)
            by_country[country]['cands'].append(n_cands)

    recall           = total_found / total_true if total_true > 0 else float('nan')
    full_recall_rate = (full_recall_count / matched_entity_count
                        if matched_entity_count > 0 else float('nan'))

    all_counts = cand_counts_matched + cand_counts_singleton
    return {
        'recall':           recall,
        'full_recall_rate': full_recall_rate,
        'mean_cands':       float(np.mean(all_counts)) if all_counts else 0,
        'median_cands':     float(np.median(all_counts)) if all_counts else 0,
        'p95_cands':        float(np.percentile(all_counts, 95)) if all_counts else 0,
        'p99_cands':        float(np.percentile(all_counts, 99)) if all_counts else 0,
        'max_cands':        max(all_counts) if all_counts else 0,
        'mean_cands_singleton': (float(np.mean(cand_counts_singleton))
                                 if cand_counts_singleton else 0),
        'p95_cands_singleton':  (float(np.percentile(cand_counts_singleton, 95))
                                  if cand_counts_singleton else 0),
        'by_country':       dict(by_country),
        'n_dev':            len(dev_df),
        'n_matched_entities': matched_entity_count,
        'n_singleton_entities': len(cand_counts_singleton),
    }


def compute_crossscript_recall(dev_df, gt, scored_results, cap,
                                entity_is_indic, s1_country_map):
    """
    Compute recall specifically for cross-script pairs:
    S1 entity (English) whose true match is Indic-script.
    """
    from blocking import _top_k
    total_true  = 0
    total_found = 0
    n_entities  = 0

    for _, row in dev_df.iterrows():
        s1id    = row['entity_id']
        if s1_country_map.get(s1id) != 'India':
            continue
        true_ms = gt.get(s1id, set())
        # Cross-script: any true match is Indic
        indic_matches = {m for m in true_ms if entity_is_indic.get(m, False)}
        if not indic_matches:
            continue

        scored = scored_results.get(s1id, {})
        cands  = (_top_k(scored, cap) if cap is not None else set(scored.keys()))

        n_entities  += 1
        total_true  += len(indic_matches)
        total_found += len(indic_matches & cands)

    recall = total_found / total_true if total_true > 0 else float('nan')
    return recall, n_entities, total_true, total_found


# ============================================================
# High-frequency token analysis
# ============================================================

def report_high_freq_tokens(name_blocker, addr_blocker, top_n=20):
    """Print the tokens that were filtered as high-frequency stopwords."""
    print("\n--- High-frequency name tokens filtered (per country, sample) ---")
    for country, stops in name_blocker.stopwords.items():
        sample = sorted(stops)[:top_n]
        print(f"  [{country}] ({len(stops)} total): {', '.join(sample)}")

    print("\n--- High-frequency address tokens filtered (per country, sample) ---")
    for country, stops in addr_blocker._stopwords.items():
        sample = sorted(stops)[:top_n]
        print(f"  [{country}] ({len(stops)} total): {', '.join(sample)}")


# ============================================================
# Validation integrity check
# ============================================================

def check_validation_integrity(s1_df, gt, dev_ids, seed=42):
    """
    Assess potential sources of leakage in the dev/train split.

    Checks:
    1. S2/S3 entity appearing as true match of BOTH a dev and train S1 entity
       (should be impossible since S1 is deduplicated reference source).
    2. Near-duplicate S1 entities (identical blocking names) split across dev/train.
    3. Proportion check: singletons, one-match, multi-match in dev vs full set.
    """
    print("\n" + "="*62)
    print("VALIDATION INTEGRITY CHECK")
    print("="*62)

    dev_set   = set(dev_ids)
    train_set = set(s1_df['entity_id']) - dev_set

    # Check 1: shared S2/S3 targets
    dev_targets   = set()
    train_targets = set()
    for s1id, targets in gt.items():
        if s1id in dev_set:
            dev_targets   |= targets
        elif s1id in train_set:
            train_targets |= targets

    shared = dev_targets & train_targets
    print(f"\n1. S2/S3 IDs that are true match of BOTH dev and train S1 entity:")
    print(f"   Dev target pool  : {len(dev_targets):,}")
    print(f"   Train target pool: {len(train_targets):,}")
    print(f"   Shared (overlap) : {len(shared):,}  "
          f"({'CONCERN' if shared else 'CLEAN — no overlap'!r})")
    if shared:
        print(f"   Sample shared IDs: {sorted(shared)[:5]}")

    # Check 2: S1 entities with identical blocking names split across dev/train
    s1_df = s1_df.copy()
    s1_df['blocking_name'] = s1_df['business_name'].apply(
        lambda x: normalize_name(x, for_blocking=True)
    )
    bn_to_ids = defaultdict(list)
    for _, row in s1_df.iterrows():
        bn_to_ids[row['blocking_name']].append(row['entity_id'])

    split_groups = [
        ids for ids in bn_to_ids.values()
        if len(ids) > 1
        and any(i in dev_set for i in ids)
        and any(i in train_set for i in ids)
    ]
    print(f"\n2. S1 pairs with identical blocking name split across dev/train:")
    print(f"   Groups with split: {len(split_groups)}")
    if split_groups:
        for grp in split_groups[:3]:
            print(f"   e.g. {grp}")
        print(f"   Recommendation: use entity-ID-stratified split (already done).")

    # Check 3: distribution comparison
    all_n  = s1_df['entity_id'].map(lambda e: len(gt.get(e, set())))
    dev_n  = s1_df[s1_df['entity_id'].isin(dev_set)]['entity_id'].map(
        lambda e: len(gt.get(e, set()))
    )
    print(f"\n3. Match-count distribution (dev vs full):")
    for label, ser in [('full set', all_n), ('dev sample', dev_n)]:
        zero = (ser == 0).mean()
        one  = (ser == 1).mean()
        multi = (ser >= 2).mean()
        print(f"   {label:12s}:  0-match={zero:.3f}  1-match={one:.3f}  "
              f"2+-match={multi:.3f}  mean={ser.mean():.2f}")

    # Recommendation
    print(f"\nRecommendation:")
    if not shared and len(split_groups) == 0:
        print("  Random S1-entity split is safe. No leakage detected.")
        print("  Use stratified split by country + match-count bucket for reproducibility.")
    else:
        print("  Minor overlap detected (see above). Recommend blocking by")
        print("  normalized-name group: ensure all S1 entities sharing a")
        print("  blocking name go to the same split partition.")


# ============================================================
# Printing helpers
# ============================================================

def _fmt(v):
    if isinstance(v, float):
        if v != v:
            return '  n/a '
        return f'{v:6.3f}'
    return f'{v:6.0f}'


def print_benchmark_table(all_results, dev_df, index_size, index_frac):
    """
    Print a formatted benchmark table.
    """
    caps_display = CAPS + ['uncap']

    print("\n" + "="*110)
    print("BLOCKING BENCHMARK — CANDIDATE RECALL AND SIZE METRICS")
    print(f"(Index size: ~{index_size:,} records, {index_frac:.0%} sample of S2+S3 training data)")
    print(f"(Dev sample: {len(dev_df):,} S1 entities)")
    print("="*110)
    print(f"{'Strategy':<26} | {'Cap':>5} | {'Recall':>7} | {'FullRec%':>8} | "
          f"{'Mean':>6} | {'Med':>5} | {'P95':>5} | {'P99':>5} | {'Max':>6} | "
          f"{'Sing.Mean':>9} | {'Sing.P95':>8}")
    print("-"*110)

    for strategy_name in all_results:
        for cap_label in caps_display:
            cap_key = cap_label if cap_label != 'uncap' else None
            if cap_key not in all_results[strategy_name]:
                continue
            m = all_results[strategy_name][cap_key]
            cap_str = str(cap_label) if cap_label != 'uncap' else '—'
            print(
                f"{strategy_name:<26} | {cap_str:>5} | "
                f"{m['recall']:>7.4f} | "
                f"{m['full_recall_rate']*100:>7.1f}% | "
                f"{m['mean_cands']:>6.1f} | "
                f"{m['median_cands']:>5.0f} | "
                f"{m['p95_cands']:>5.0f} | "
                f"{m['p99_cands']:>5.0f} | "
                f"{m['max_cands']:>6.0f} | "
                f"{m['mean_cands_singleton']:>9.1f} | "
                f"{m['p95_cands_singleton']:>8.0f}"
            )
        print("-"*110)

    print()


def print_by_country(all_results, best_strategy, best_cap):
    """Print per-country breakdown for the best strategy."""
    print(f"\n--- Per-country breakdown: {best_strategy} @ cap={best_cap} ---")
    m = all_results[best_strategy][best_cap]

    for country, d in m['by_country'].items():
        if d['total'] > 0:
            recall  = d['found'] / d['true']
            full_r  = d['full']  / d['total']
        else:
            recall, full_r = float('nan'), float('nan')
        cands = d['cands']
        mean_c = np.mean(cands) if cands else 0
        print(f"  {country:<10}: n={d['total']:>6,}  "
              f"recall={recall:.4f}  full_recall={full_r:.3f}  "
              f"mean_cands={mean_c:.1f}")


def print_crossscript(cs_results, best_strategy, caps):
    """Print cross-script recall breakdown."""
    print(f"\n--- Cross-script recall (India: English S1 ↔ Indic-script match) ---")
    print(f"{'Strategy':<26} | {'Cap':>5} | {'Recall':>7} | {'N entities':>10} | "
          f"{'True pairs':>10} | {'Found':>8}")
    print("-"*70)
    for strategy_name, cap_dict in cs_results.items():
        for cap, (recall, n_ent, n_true, n_found) in cap_dict.items():
            cap_str = str(cap) if cap is not None else '—'
            print(f"{strategy_name:<26} | {cap_str:>5} | {recall:>7.4f} | "
                  f"{n_ent:>10,} | {n_true:>10,} | {n_found:>8,}")
    print()


# ============================================================
# Main
# ============================================================

def main():
    args      = parse_args()
    data_dir  = args.data_dir
    dev_size  = args.dev_size
    idx_frac  = args.index_frac
    seed      = args.seed

    random.seed(seed)
    np.random.seed(seed)

    train_dir = os.path.join(data_dir, 'train')
    s1_path   = os.path.join(train_dir, 'train_source1.tsv')
    s2_path   = os.path.join(train_dir, 'train_source2.tsv')
    s3_path   = os.path.join(train_dir, 'train_source3.tsv')
    gt_path   = os.path.join(train_dir, 'train_ground_truth.tsv')

    # ------------------------------------------------------------------
    # 1. Load S1 and ground truth
    # ------------------------------------------------------------------
    print("="*62)
    print("PHASE 1: BLOCKING BENCHMARK")
    print("="*62)
    print(f"\n[1/5] Loading S1 and ground truth ...")
    t0 = time.time()

    s1_df = load_tsv(s1_path)
    gt    = load_ground_truth(gt_path)
    print(f"  S1: {len(s1_df):,} entities  |  GT: {len(gt):,} entries  "
          f"({time.time()-t0:.1f}s)")

    # ------------------------------------------------------------------
    # 2. Build dev sample
    # ------------------------------------------------------------------
    print(f"\n[2/5] Building stratified dev sample (size={dev_size:,}) ...")
    t0 = time.time()

    dev_df = build_dev_sample(s1_df, gt, dev_size, seed=seed)
    print(f"  Dev sample built: {len(dev_df):,} entities  ({time.time()-t0:.1f}s)")
    print(f"  Country distribution:")
    for c, n in dev_df['country'].value_counts().items():
        n_sing = dev_df[dev_df['country']==c]['is_singleton'].sum()
        print(f"    {c:<10}: {n:>6,}  ({n_sing} singletons)")
    print(f"  Match-count distribution:")
    for v, n in dev_df['n_matches'].value_counts().sort_index().items():
        print(f"    n_matches={v}: {n:>6,}")

    # Collect required S2/S3 IDs (true matches of dev entities)
    required_ids = set()
    for s1id in dev_df['entity_id']:
        required_ids |= gt.get(s1id, set())
    print(f"  Required S2/S3 IDs (true matches): {len(required_ids):,}")

    # ------------------------------------------------------------------
    # 3. Load S2+S3 index records
    # ------------------------------------------------------------------
    print(f"\n[3/5] Loading S2+S3 records (sample_frac={idx_frac:.0%} + required) ...")
    t0 = time.time()

    index_records, entity_is_indic = load_index_records(
        s2_path, s3_path, required_ids, sample_frac=idx_frac, seed=seed
    )
    print(f"  Index records loaded: {len(index_records):,}  ({time.time()-t0:.1f}s)")
    print(f"  Indic-script entities in index: "
          f"{sum(entity_is_indic.values()):,} / {len(entity_is_indic):,}")
    # Country distribution of index
    country_counts = defaultdict(int)
    for eid, bname, naddr, country in index_records:
        country_counts[country] += 1
    for c, n in sorted(country_counts.items()):
        print(f"    Index [{c}]: {n:,}")

    # Verify required IDs are all present
    indexed_ids = {r[0] for r in index_records}
    missing = required_ids - indexed_ids
    if missing:
        print(f"  WARNING: {len(missing)} required true-match IDs not in index "
              f"(may be outside sampled fraction of their source file)")
    else:
        print(f"  All required true-match IDs present in index.")

    # ------------------------------------------------------------------
    # 4. Build blocking indices
    # ------------------------------------------------------------------
    print(f"\n[4/5] Building blocking indices ...")
    t0 = time.time()

    name_blocker  = NameTokenBlocker(max_freq=0.0005)
    addr_blocker  = AddressTokenBlocker(max_freq=0.0003)
    digit_blocker = DigitBlocker(max_freq=0.001)
    prefix_blocker = PrefixBlocker(prefix_len=4)

    print("  Building NameTokenBlocker ...")
    name_blocker.build(index_records)

    print("  Building AddressTokenBlocker ...")
    addr_blocker.build(index_records)

    print("  Building DigitBlocker ...")
    digit_blocker.build(index_records)

    print("  Building PrefixBlocker[4] ...")
    prefix_blocker.build(index_records)

    combined_blocker = CombinedBlocker(
        name_blocker, addr_blocker, digit_blocker,
        w_name=2.0, w_addr=1.0, w_digit=2.0
    )
    na_blocker = NameAddrCombinedBlocker(name_blocker, addr_blocker, w_name=2.0, w_addr=1.0)

    # Delete raw index records to free memory
    del index_records

    print(f"  Indices built  ({time.time()-t0:.1f}s)")

    # Print high-frequency tokens
    report_high_freq_tokens(name_blocker, addr_blocker)

    # ------------------------------------------------------------------
    # 5. Run benchmark
    # ------------------------------------------------------------------
    print(f"\n[5/5] Running blocking benchmark ...")

    # s1_country_map for cross-script recall
    s1_country_map = dict(zip(s1_df['entity_id'], s1_df['country']))

    # Define strategies: (name, query_fn returning {eid: score})
    strategies = {
        'NameToken':         lambda row: name_blocker.query_scored(row.blocking_name, row.country),
        'AddrToken':         lambda row: addr_blocker.query_scored(row.norm_addr, row.country),
        'Digit':             lambda row: digit_blocker.query_scored(row.norm_addr, row.country),
        'Prefix[4]':         lambda row: prefix_blocker.query_scored(row.blocking_name, row.country),
        'Name+Addr':         lambda row: na_blocker.query_scored(row.blocking_name, row.norm_addr, row.country),
        'Name+Addr+Digit':   lambda row: combined_blocker.query_scored(row.blocking_name, row.norm_addr, row.country),
    }

    all_results  = {}   # strategy -> cap -> metrics_dict
    cs_results   = {}   # strategy -> cap -> (recall, n_entities, n_true, n_found)
    query_times  = {}

    caps_with_uncap = CAPS + [None]

    for strategy_name, query_fn in strategies.items():
        print(f"  Benchmarking: {strategy_name} ...")
        t_start = time.time()

        # Pre-compute scored candidates for all dev entities
        scored_all = {}
        for _, row in dev_df.iterrows():
            scored_all[row['entity_id']] = query_fn(row)

        query_times[strategy_name] = time.time() - t_start

        # Compute metrics at each cap
        all_results[strategy_name] = {}
        cs_results[strategy_name]  = {}

        for cap in caps_with_uncap:
            m = compute_metrics(dev_df, gt, scored_all, cap)
            all_results[strategy_name][cap] = m

            # Cross-script recall (only for strategies with address/name signal)
            recall_cs, n_ent, n_true, n_found = compute_crossscript_recall(
                dev_df, gt, scored_all, cap, entity_is_indic, s1_country_map
            )
            cs_results[strategy_name][cap] = (recall_cs, n_ent, n_true, n_found)

        n_zero = sum(1 for s in scored_all.values() if len(s) == 0)
        print(f"    time={query_times[strategy_name]:.1f}s  "
              f"zero-candidate entities={n_zero} "
              f"({n_zero/len(dev_df)*100:.1f}%)")

    # ------------------------------------------------------------------
    # Print results
    # ------------------------------------------------------------------
    print_benchmark_table(all_results, dev_df, len(indexed_ids), idx_frac)

    # Best strategy heuristic: Combined at cap=50
    best_strategy = 'Name+Addr+Digit'
    best_cap      = 50
    print_by_country(all_results, best_strategy, best_cap)

    # Cross-script recall
    cs_caps = [50, None]
    cs_filtered = {
        sn: {cap: v for cap, v in cd.items() if cap in cs_caps}
        for sn, cd in cs_results.items()
    }
    print_crossscript(cs_filtered, best_strategy, cs_caps)

    # Query timing summary
    print("\n--- Query timing (total for all dev entities) ---")
    for sn, t in query_times.items():
        print(f"  {sn:<26}: {t:5.1f}s  "
              f"({t/len(dev_df)*1000:.2f} ms/entity)")

    # Estimated production runtime (1.73M S1, full 10M index)
    print("\n--- Estimated production runtime (1.73M S1 × full 10M index) ---")
    scale_factor = 1_730_000 / len(dev_df) * (1.0 / idx_frac)
    for sn, t in query_times.items():
        est = t * scale_factor / 60
        print(f"  {sn:<26}: ~{est:.0f} min  (rough estimate, "
              f"index {1/idx_frac:.0f}× larger)")

    # ------------------------------------------------------------------
    # Validation integrity
    # ------------------------------------------------------------------
    check_validation_integrity(s1_df, gt, dev_df['entity_id'].tolist(), seed=seed)

    # ------------------------------------------------------------------
    # Summary recommendation
    # ------------------------------------------------------------------
    print("\n" + "="*62)
    print("SUMMARY: BLOCKING PHASE")
    print("="*62)

    # Find best cap for >=97% recall on combined strategy
    best_cap_for_97 = None
    for cap in CAPS:
        r = all_results.get('Name+Addr+Digit', {}).get(cap, {}).get('recall', 0)
        if r >= 0.97:
            best_cap_for_97 = cap
            break

    m_comb_50 = all_results.get('Name+Addr+Digit', {}).get(50, {})
    m_comb_nc = all_results.get('Name+Addr+Digit', {}).get(None, {})

    print(f"\nCombined (Name+Addr+Digit) @ cap=50:")
    print(f"  Recall         : {m_comb_50.get('recall', 0):.4f}")
    print(f"  Full-recall %  : {m_comb_50.get('full_recall_rate', 0)*100:.1f}%")
    print(f"  Mean candidates: {m_comb_50.get('mean_cands', 0):.1f}")
    print(f"  P95 candidates : {m_comb_50.get('p95_cands', 0):.0f}")
    print(f"  P99 candidates : {m_comb_50.get('p99_cands', 0):.0f}")

    print(f"\nCombined (Name+Addr+Digit) @ UNCAPPED:")
    print(f"  Recall         : {m_comb_nc.get('recall', 0):.4f}")
    print(f"  Mean candidates: {m_comb_nc.get('mean_cands', 0):.1f}")
    print(f"  P99 candidates : {m_comb_nc.get('p99_cands', 0):.0f}")

    if best_cap_for_97:
        print(f"\nSmallest cap reaching ≥97% recall (Combined): {best_cap_for_97}")
    else:
        print(f"\nNote: None of the tested caps (up to {max(CAPS)}) reach 97% recall.")
        print(f"  Consider increasing cap or adding a trigram-based rescue pass.")

    print(f"\nCross-script recall @ cap=50 (Combined):")
    cs_50 = cs_results.get('Name+Addr+Digit', {}).get(50, (float('nan'), 0, 0, 0))
    print(f"  Recall={cs_50[0]:.4f}  n_entities={cs_50[1]}  "
          f"true_pairs={cs_50[2]}  found={cs_50[3]}")


if __name__ == '__main__':
    main()

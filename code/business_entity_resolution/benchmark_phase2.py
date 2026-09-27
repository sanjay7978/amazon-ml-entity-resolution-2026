#!/usr/bin/env python3
"""
benchmark_phase2.py — Phase 2 IDF-weighted retrieval benchmark.

Compares IDF-weighted retrieval against Phase 1 blocking baselines.
For every strategy reports:
  - Blocking recall  : uncapped recall (was true match in candidate pool at all?)
  - Ranking recall   : recall at each cap  (was true match in top-K by score?)
  - Blocking vs ranking gap: how much recall is lost by capping
  - Per-country, per-match-count, cross-script, singleton breakdown

IDF scoring formula (computed from corpus token frequencies, NOT ground truth):
    IDF(token, country) = log((N + 1) / (df + 1)) + 1
    score(q, c) = w_name × Σ IDF_name(t) for shared name tokens
                + w_addr × Σ IDF_addr(t) for shared addr tokens
                + w_digit × Σ IDF_digit(d) for shared digit seqs

Run from student_resource/code/business_entity_resolution/:
    python benchmark_phase2.py

Options:
    --data-dir   path to dataset/ folder           (default: ../../dataset)
    --dev-size   number of S1 entities to sample   (default: 20000)
    --index-frac fraction of S2+S3 to index        (default: 0.25)
    --seed       random seed                        (default: 42)
"""

import os
import sys
import time
import random
import argparse
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

try:
    import pandas as pd
except ImportError:
    sys.exit("pandas is required: pip install pandas")

from normalize import normalize_name, normalize_address, has_indic
from blocking import (
    NameTokenBlocker, AddressTokenBlocker, DigitBlocker, CombinedBlocker,
    _top_k as p1_top_k,
)
from retrieval import (
    IDFNameRetriever, IDFAddressRetriever, IDFDigitRetriever,
    IDFCombinedRetriever, channel_capped_union, _top_k,
)

# ============================================================
# Configuration
# ============================================================
CAPS = [20, 30, 50, 75, 100, 150]
_UNCAPPED = None


# ============================================================
# Argument parsing
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(description="Phase-2 IDF retrieval benchmark")
    p.add_argument("--data-dir",   default="../../dataset")
    p.add_argument("--dev-size",   type=int, default=20_000)
    p.add_argument("--index-frac", type=float, default=0.25)
    p.add_argument("--seed",       type=int, default=42)
    return p.parse_args()


# ============================================================
# Data loading  (same logic as Phase 1 benchmark)
# ============================================================

def load_tsv(path, cols=None):
    kw = dict(sep='\t', dtype=str, na_values=[''], keep_default_na=False)
    if cols:
        kw['usecols'] = cols
    return pd.read_csv(path, **kw).fillna('')


def load_ground_truth(path):
    df = load_tsv(path)
    gt = {}
    for _, row in df.iterrows():
        s1id = row['source1_entity_id']
        raw  = row.get('matched_entity_ids', '').strip()
        gt[s1id] = {m.strip() for m in raw.split(',') if m.strip()} if raw else set()
    return gt


# ============================================================
# Dev sample construction  (identical stratification to Phase 1)
# ============================================================

def build_dev_sample(s1_df, gt, dev_size, seed=42):
    rng    = random.Random(seed)
    s1_df  = s1_df.copy()
    s1_df['n_matches']    = s1_df['entity_id'].map(lambda e: len(gt.get(e, set())))
    s1_df['is_singleton'] = (s1_df['n_matches'] == 0)
    s1_df['blocking_name'] = s1_df['business_name'].apply(
        lambda x: normalize_name(x, for_blocking=True)
    )
    s1_df['norm_addr'] = s1_df['business_address'].apply(normalize_address)

    country_counts = s1_df['country'].value_counts().to_dict()
    total_countries = sum(country_counts.values())
    samples = []

    for country, count in sorted(country_counts.items(), key=lambda x: -x[1]):
        proportion = count / total_countries
        target     = int(round(proportion * dev_size))
        cdf        = s1_df[s1_df['country'] == country]
        singletons    = cdf[cdf['is_singleton']]
        non_singletons = cdf[~cdf['is_singleton']]
        n_sing  = min(len(singletons),
                      max(1, int(len(singletons) / len(cdf) * target)))
        n_nonsi = min(len(non_singletons), target - n_sing)
        samples.append(singletons.sample(n=n_sing, random_state=seed))
        samples.append(non_singletons.sample(n=n_nonsi, random_state=seed,
                                             replace=False))

    dev_df = pd.concat(samples, ignore_index=True).drop_duplicates(subset='entity_id')
    if len(dev_df) > dev_size:
        dev_df = dev_df.sample(n=dev_size, random_state=seed)
    elif len(dev_df) < dev_size:
        extra  = s1_df[~s1_df['entity_id'].isin(dev_df['entity_id'])]
        needed = dev_size - len(dev_df)
        if len(extra) >= needed:
            extra = extra.sample(n=needed, random_state=seed)
        dev_df = pd.concat([dev_df, extra], ignore_index=True)
    return dev_df.reset_index(drop=True)


# ============================================================
# Index construction  (identical sampling to Phase 1)
# ============================================================

def load_index_records(s2_path, s3_path, required_ids, sample_frac, seed=42):
    rng            = random.Random(seed)
    records        = []
    entity_is_indic = {}

    for src_path in [s2_path, s3_path]:
        for chunk in pd.read_csv(
            src_path, sep='\t', dtype=str,
            na_values=[''], keep_default_na=False,
            chunksize=200_000
        ):
            chunk = chunk.fillna('')
            for i in range(len(chunk)):
                eid      = chunk['entity_id'].iloc[i]
                raw_name = chunk['business_name'].iloc[i]
                raw_addr = chunk['business_address'].iloc[i]
                country  = chunk['country'].iloc[i]
                if eid not in required_ids and rng.random() > sample_frac:
                    continue
                bname = normalize_name(raw_name, for_blocking=True)
                naddr = normalize_address(raw_addr)
                records.append((eid, bname, naddr, country))
                entity_is_indic[eid] = has_indic(raw_name)

    return records, entity_is_indic


# ============================================================
# Metrics
# ============================================================

def compute_metrics(dev_df, gt, scored_results, cap):
    """
    Compute recall + candidate-size metrics for one strategy at one cap.

    When cap is None → computes blocking recall (uncapped pool).
    When cap is int  → computes ranking recall (top-K by score).
    """
    total_true   = 0
    total_found  = 0
    full_recall_count  = 0
    matched_entity_count = 0

    cand_counts_matched   = []
    cand_counts_singleton = []

    by_country = defaultdict(lambda: dict(true=0, found=0, full=0, total=0,
                                           cands=[]))
    by_n_match = defaultdict(lambda: dict(true=0, found=0, full=0, total=0))

    for _, row in dev_df.iterrows():
        s1id    = row['entity_id']
        country = row['country']
        n_match = int(row['n_matches'])
        true_ms = gt.get(s1id, set())
        n_true  = len(true_ms)

        scored = scored_results.get(s1id, {})
        cands  = (set(scored.keys()) if cap is None else _top_k(scored, cap))
        n_cands = len(cands)

        if n_true > 0:
            found = len(true_ms & cands)
            total_true  += n_true
            total_found += found
            if found == n_true:
                full_recall_count += 1
            matched_entity_count += 1
            cand_counts_matched.append(n_cands)

            bc = by_country[country]
            bc['true']  += n_true
            bc['found'] += found
            bc['full']  += int(found == n_true)
            bc['total'] += 1
            bc['cands'].append(n_cands)

            bm = by_n_match[n_match]
            bm['true']  += n_true
            bm['found'] += found
            bm['full']  += int(found == n_true)
            bm['total'] += 1
        else:
            cand_counts_singleton.append(n_cands)
            by_country[country]['cands'].append(n_cands)

    recall           = total_found / total_true if total_true else float('nan')
    full_recall_rate = full_recall_count / matched_entity_count if matched_entity_count else float('nan')

    all_counts = cand_counts_matched + cand_counts_singleton
    return {
        'recall':               recall,
        'full_recall_rate':     full_recall_rate,
        'mean_cands':           float(np.mean(all_counts)) if all_counts else 0,
        'median_cands':         float(np.median(all_counts)) if all_counts else 0,
        'p95_cands':            float(np.percentile(all_counts, 95)) if all_counts else 0,
        'p99_cands':            float(np.percentile(all_counts, 99)) if all_counts else 0,
        'max_cands':            max(all_counts) if all_counts else 0,
        'mean_cands_singleton': (float(np.mean(cand_counts_singleton))
                                 if cand_counts_singleton else 0),
        'p95_cands_singleton':  (float(np.percentile(cand_counts_singleton, 95))
                                  if cand_counts_singleton else 0),
        'by_country':           dict(by_country),
        'by_n_match':           dict(by_n_match),
        'n_dev':                len(dev_df),
        'n_matched_entities':   matched_entity_count,
        'n_singleton_entities': len(cand_counts_singleton),
    }


def compute_crossscript_recall(dev_df, gt, scored_results, cap,
                                entity_is_indic, s1_country_map):
    total_true  = 0
    total_found = 0
    n_entities  = 0

    for _, row in dev_df.iterrows():
        s1id = row['entity_id']
        if s1_country_map.get(s1id) != 'India':
            continue
        true_ms       = gt.get(s1id, set())
        indic_matches = {m for m in true_ms if entity_is_indic.get(m, False)}
        if not indic_matches:
            continue

        scored = scored_results.get(s1id, {})
        cands  = (set(scored.keys()) if cap is None else _top_k(scored, cap))

        n_entities  += 1
        total_true  += len(indic_matches)
        total_found += len(indic_matches & cands)

    recall = total_found / total_true if total_true else float('nan')
    return recall, n_entities, total_true, total_found


# ============================================================
# Printing helpers
# ============================================================

def print_benchmark_table(all_results, dev_df, index_size, index_frac):
    caps_display = CAPS + ['BLOCK']

    print("\n" + "="*125)
    print("PHASE 2: IDF-WEIGHTED RETRIEVAL BENCHMARK")
    print(f"(Index: ~{index_size:,} records, {index_frac:.0%} sample | Dev: {len(dev_df):,} S1 entities)")
    print(f"Cap column 'BLOCK' = uncapped (blocking recall). Other caps = ranking recall at K.")
    print("="*125)
    print(f"{'Strategy':<30} | {'Cap':>6} | {'Recall':>7} | {'FullRec%':>8} | "
          f"{'Mean':>6} | {'Med':>5} | {'P95':>5} | {'P99':>5} | {'Max':>6} | "
          f"{'S.Mean':>6} | {'S.P95':>5}")
    print("-"*125)

    for strategy_name in all_results:
        for cap_label in caps_display:
            cap_key = None if cap_label == 'BLOCK' else cap_label
            if cap_key not in all_results[strategy_name]:
                continue
            m       = all_results[strategy_name][cap_key]
            cap_str = 'BLOCK' if cap_label == 'BLOCK' else str(cap_label)
            sing_m  = m.get('mean_cands_singleton', 0)
            sing_p  = m.get('p95_cands_singleton',  0)
            print(
                f"{strategy_name:<30} | {cap_str:>6} | "
                f"{m['recall']:>7.4f} | "
                f"{m['full_recall_rate']*100:>7.1f}% | "
                f"{m['mean_cands']:>6.1f} | "
                f"{m['median_cands']:>5.0f} | "
                f"{m['p95_cands']:>5.0f} | "
                f"{m['p99_cands']:>5.0f} | "
                f"{m['max_cands']:>6.0f} | "
                f"{sing_m:>6.1f} | "
                f"{sing_p:>5.0f}"
            )
        print("-"*125)
    print()


def print_blocking_vs_ranking_gap(all_results, strategies_to_show, caps_to_show):
    print("\n--- Blocking recall vs ranking recall gap ---")
    print(f"(Δ = blocking_recall − ranking_recall@K; larger Δ → more lost to poor ranking)")
    print(f"{'Strategy':<30} | {'Blocking':>8} | " +
          ' | '.join(f'@{c:>3}' for c in caps_to_show) +
          ' | ' + ' | '.join(f'Δ@{c:>3}' for c in caps_to_show))
    print("-"*120)

    for sn in strategies_to_show:
        if sn not in all_results:
            continue
        block_r = all_results[sn].get(None, {}).get('recall', float('nan'))
        rank_r  = {c: all_results[sn].get(c, {}).get('recall', float('nan'))
                   for c in caps_to_show}
        gaps    = {c: block_r - r for c, r in rank_r.items()}
        r_str   = ' | '.join(f'{rank_r[c]:>5.3f}' for c in caps_to_show)
        g_str   = ' | '.join(f'{gaps[c]:>5.3f}' for c in caps_to_show)
        print(f"{sn:<30} | {block_r:>8.4f} | {r_str} | {g_str}")
    print()


def print_by_country(all_results, strategy, cap):
    m = all_results.get(strategy, {}).get(cap, {})
    if not m:
        return
    cap_str = 'BLOCK' if cap is None else str(cap)
    print(f"\n--- Per-country breakdown: {strategy} @ cap={cap_str} ---")
    for country, d in sorted(m['by_country'].items()):
        if d.get('total', 0) > 0:
            recall = d['found'] / d['true']
            full_r = d['full'] / d['total']
        else:
            recall = full_r = float('nan')
        cands  = d.get('cands', [])
        mean_c = np.mean(cands) if cands else 0
        p95_c  = np.percentile(cands, 95) if cands else 0
        print(f"  {country:<12}: n={d.get('total',0):>6,}  "
              f"recall={recall:.4f}  full_rec={full_r:.3f}  "
              f"mean_cands={mean_c:.1f}  p95={p95_c:.0f}")


def print_by_n_match(all_results, strategy, cap):
    m = all_results.get(strategy, {}).get(cap, {})
    if not m:
        return
    cap_str = 'BLOCK' if cap is None else str(cap)
    print(f"\n--- By match-count bucket: {strategy} @ cap={cap_str} ---")
    for n_match, d in sorted(m['by_n_match'].items()):
        if d.get('total', 0) > 0:
            recall = d['found'] / d['true']
            full_r = d['full'] / d['total']
        else:
            recall = full_r = float('nan')
        print(f"  n_match={n_match}: entities={d.get('total',0):>6,}  "
              f"recall={recall:.4f}  full_rec={full_r:.3f}")


def print_crossscript(cs_results, caps):
    print(f"\n--- Cross-script recall (India: English S1 ↔ Indic-script match) ---")
    print(f"{'Strategy':<30} | {'Cap':>6} | {'Recall':>7} | {'N ent':>7} | "
          f"{'TruePairs':>9} | {'Found':>8}")
    print("-"*80)
    show_caps = caps + [None]
    for sn, cap_dict in cs_results.items():
        for cap, (recall, n_ent, n_true, n_found) in cap_dict.items():
            if cap not in show_caps:
                continue
            cap_str = 'BLOCK' if cap is None else str(cap)
            print(f"{sn:<30} | {cap_str:>6} | {recall:>7.4f} | {n_ent:>7,} | "
                  f"{n_true:>9,} | {n_found:>8,}")
    print()


# ============================================================
# Main
# ============================================================

def main():
    args     = parse_args()
    data_dir = args.data_dir
    dev_size = args.dev_size
    idx_frac = args.index_frac
    seed     = args.seed

    random.seed(seed)
    np.random.seed(seed)

    train_dir = os.path.join(data_dir, 'train')
    s1_path   = os.path.join(train_dir, 'train_source1.tsv')
    s2_path   = os.path.join(train_dir, 'train_source2.tsv')
    s3_path   = os.path.join(train_dir, 'train_source3.tsv')
    gt_path   = os.path.join(train_dir, 'train_ground_truth.tsv')

    # ------------------------------------------------------------------
    print("="*70)
    print("PHASE 2: IDF-WEIGHTED RETRIEVAL BENCHMARK")
    print("="*70)

    # 1. Load S1 + ground truth
    print(f"\n[1/5] Loading S1 and ground truth ...")
    t0    = time.time()
    s1_df = load_tsv(s1_path)
    gt    = load_ground_truth(gt_path)
    print(f"  S1: {len(s1_df):,} entities | GT: {len(gt):,} entries  "
          f"({time.time()-t0:.1f}s)")

    # 2. Build dev sample
    print(f"\n[2/5] Building stratified dev sample (size={dev_size:,}) ...")
    t0     = time.time()
    dev_df = build_dev_sample(s1_df, gt, dev_size, seed=seed)
    print(f"  Dev sample: {len(dev_df):,} entities  ({time.time()-t0:.1f}s)")
    for c, n in dev_df['country'].value_counts().items():
        n_sing = dev_df[dev_df['country'] == c]['is_singleton'].sum()
        print(f"    {c:<12}: {n:>6,}  ({n_sing} singletons)")
    print(f"  Match-count distribution:")
    for v, n in dev_df['n_matches'].value_counts().sort_index().items():
        print(f"    n_matches={v}: {n:>6,}")

    required_ids = set()
    for s1id in dev_df['entity_id']:
        required_ids |= gt.get(s1id, set())
    print(f"  Required S2/S3 IDs: {len(required_ids):,}")

    # 3. Load S2+S3 index records
    print(f"\n[3/5] Loading S2+S3 records (frac={idx_frac:.0%} + required) ...")
    t0 = time.time()
    index_records, entity_is_indic = load_index_records(
        s2_path, s3_path, required_ids, sample_frac=idx_frac, seed=seed
    )
    indexed_ids    = {r[0] for r in index_records}
    country_counts = defaultdict(int)
    for eid, bname, naddr, country in index_records:
        country_counts[country] += 1
    print(f"  Index records: {len(index_records):,}  ({time.time()-t0:.1f}s)")
    for c, n in sorted(country_counts.items()):
        print(f"    [{c}]: {n:,}")
    missing = required_ids - indexed_ids
    if missing:
        print(f"  WARNING: {len(missing)} required IDs not in index")
    else:
        print(f"  All required true-match IDs present.")

    # 4. Build Phase 1 AND Phase 2 indices
    print(f"\n[4/5] Building indices ...")
    t0 = time.time()

    # Phase 1 blockers (baseline)
    p1_name  = NameTokenBlocker(max_freq=0.0005)
    p1_addr  = AddressTokenBlocker(max_freq=0.0003)
    p1_digit = DigitBlocker(max_freq=0.001)

    print("  [Phase 1] NameTokenBlocker ...")
    p1_name.build(index_records, verbose=True)
    print("  [Phase 1] AddressTokenBlocker ...")
    p1_addr.build(index_records, verbose=True)
    print("  [Phase 1] DigitBlocker ...")
    p1_digit.build(index_records, verbose=True)

    p1_combined = CombinedBlocker(p1_name, p1_addr, p1_digit,
                                  w_name=2.0, w_addr=1.0, w_digit=2.0)

    # Phase 2 IDF retrievers (same thresholds as Phase 1)
    idf_name  = IDFNameRetriever(max_freq=0.0005)
    idf_addr  = IDFAddressRetriever(max_freq=0.0003)
    idf_digit = IDFDigitRetriever(max_freq=0.001)

    print("  [Phase 2] IDFNameRetriever ...")
    idf_name.build(index_records, verbose=True)
    print("  [Phase 2] IDFAddressRetriever ...")
    idf_addr.build(index_records, verbose=True)
    print("  [Phase 2] IDFDigitRetriever ...")
    idf_digit.build(index_records, verbose=True)

    # IDF combined with multiple weight combos
    idf_comb_p1w   = IDFCombinedRetriever(idf_name, idf_addr, idf_digit,
                                           w_name=2.0, w_addr=1.0, w_digit=2.0)
    idf_comb_equal = IDFCombinedRetriever(idf_name, idf_addr, idf_digit,
                                           w_name=1.0, w_addr=1.0, w_digit=1.0)
    idf_comb_nheav = IDFCombinedRetriever(idf_name, idf_addr, idf_digit,
                                           w_name=3.0, w_addr=1.0, w_digit=2.0)
    idf_comb_na    = IDFCombinedRetriever(idf_name, idf_addr, idf_digit,
                                           w_name=2.0, w_addr=1.0, w_digit=0.0)

    del index_records
    print(f"  All indices built  ({time.time()-t0:.1f}s)")

    # Print IDF stopwords
    print("\n--- IDF name stopwords (high-freq, per country, first 15) ---")
    for country, stops in idf_name.stopwords.items():
        sample = sorted(stops)[:15]
        print(f"  [{country}] ({len(stops)} total): {', '.join(sample)}")

    # 5. Define strategies and run benchmark
    print(f"\n[5/5] Running benchmark ...")
    s1_country_map = dict(zip(s1_df['entity_id'], s1_df['country']))

    strategies = {
        # Phase 1 baselines (re-run for exact comparison)
        'P1-Name':          lambda r: p1_name.query_scored(r.blocking_name, r.country),
        'P1-Addr':          lambda r: p1_addr.query_scored(r.norm_addr, r.country),
        'P1-N+A+D(2/1/2)':  lambda r: p1_combined.query_scored(r.blocking_name, r.norm_addr, r.country),
        # IDF single channel
        'IDF-Name':         lambda r: idf_name.query_scored(r.blocking_name, r.country),
        'IDF-Addr':         lambda r: idf_addr.query_scored(r.norm_addr, r.country),
        'IDF-Digit':        lambda r: idf_digit.query_scored(r.norm_addr, r.country),
        # IDF combined — weight variants
        'IDF-N+A(2/1)':     lambda r: idf_comb_na.query_scored(r.blocking_name, r.norm_addr, r.country),
        'IDF-N+A+D(2/1/2)': lambda r: idf_comb_p1w.query_scored(r.blocking_name, r.norm_addr, r.country),
        'IDF-N+A+D(1/1/1)': lambda r: idf_comb_equal.query_scored(r.blocking_name, r.norm_addr, r.country),
        'IDF-N+A+D(3/1/2)': lambda r: idf_comb_nheav.query_scored(r.blocking_name, r.norm_addr, r.country),
    }

    # Channel-union strategies: pre-compute both channels, then union
    chan_union_50_50  = None  # filled after scoring pass
    chan_union_50_50_30 = None

    all_results  = {}
    cs_results   = {}
    query_times  = {}
    scored_cache = {}   # strategy -> {s1id: scored_dict}

    caps_with_uncap = CAPS + [None]

    for strategy_name, query_fn in strategies.items():
        print(f"  Benchmarking: {strategy_name} ...")
        t_start = time.time()

        scored_all = {}
        for _, row in dev_df.iterrows():
            scored_all[row['entity_id']] = query_fn(row)

        scored_cache[strategy_name] = scored_all
        query_times[strategy_name]  = time.time() - t_start

        all_results[strategy_name] = {}
        cs_results[strategy_name]  = {}

        for cap in caps_with_uncap:
            m = compute_metrics(dev_df, gt, scored_all, cap)
            all_results[strategy_name][cap] = m
            r_cs, n_ent, n_true, n_found = compute_crossscript_recall(
                dev_df, gt, scored_all, cap, entity_is_indic, s1_country_map
            )
            cs_results[strategy_name][cap] = (r_cs, n_ent, n_true, n_found)

        n_zero = sum(1 for s in scored_all.values() if len(s) == 0)
        print(f"    time={query_times[strategy_name]:.1f}s | "
              f"zero-cand entities={n_zero} ({n_zero/len(dev_df)*100:.1f}%)")

    # Channel-union strategies (no varying cap; per-channel caps are fixed)
    print("  Benchmarking: ChanUnion-N50∪A50 ...")
    t_start = time.time()
    chan_name_cache  = scored_cache['IDF-Name']
    chan_addr_cache  = scored_cache['IDF-Addr']
    chan_digit_cache = scored_cache['IDF-Digit']

    # For each channel-union variant, convert scored dicts to a set-valued scored dict
    # (score = 1 for every entity in the union, 0 outside; cap is pre-applied per channel)
    # We use a fixed per-channel cap and report this as a single configuration.
    def make_union_scored(name_cap, addr_cap, digit_cap=None):
        union_scored = {}
        for _, row in dev_df.iterrows():
            s1id = row['entity_id']
            ns   = chan_name_cache.get(s1id, {})
            as_  = chan_addr_cache.get(s1id, {})
            ds   = chan_digit_cache.get(s1id, {}) if digit_cap else None
            union_set = channel_capped_union(ns, as_, ds,
                                             name_cap=name_cap,
                                             addr_cap=addr_cap,
                                             digit_cap=digit_cap or 0)
            # Score each member of the union using the combined IDF score
            # (so further capping sorts by actual relevance, not union membership)
            ns_full  = ns
            as_full  = as_
            ds_full  = ds or {}
            combined = defaultdict(float)
            for eid in union_set:
                combined[eid] = (ns_full.get(eid, 0) * 2.0 +
                                 as_full.get(eid, 0) * 1.0 +
                                 ds_full.get(eid, 0) * 2.0)
            union_scored[s1id] = dict(combined)
        return union_scored

    cu_50_50      = make_union_scored(50, 50)
    cu_50_50_30   = make_union_scored(50, 50, 30)
    t_union = time.time() - t_start

    for sn, scored_all in [('ChanUnion-N50∪A50', cu_50_50),
                            ('ChanUnion-N50∪A50∪D30', cu_50_50_30)]:
        all_results[sn] = {}
        cs_results[sn]  = {}
        for cap in caps_with_uncap:
            m = compute_metrics(dev_df, gt, scored_all, cap)
            all_results[sn][cap] = m
            r_cs, n_ent, n_true, n_found = compute_crossscript_recall(
                dev_df, gt, scored_all, cap, entity_is_indic, s1_country_map
            )
            cs_results[sn][cap] = (r_cs, n_ent, n_true, n_found)
        query_times[sn] = t_union / 2

    # ------------------------------------------------------------------
    # Print results
    # ------------------------------------------------------------------
    print_benchmark_table(all_results, dev_df, len(indexed_ids), idx_frac)

    # Blocking vs ranking gap for key strategies
    key_strategies = [
        'P1-N+A+D(2/1/2)',
        'IDF-N+A+D(2/1/2)',
        'IDF-N+A+D(1/1/1)',
        'IDF-N+A+D(3/1/2)',
        'ChanUnion-N50∪A50',
        'ChanUnion-N50∪A50∪D30',
    ]
    print_blocking_vs_ranking_gap(all_results, key_strategies, [50, 100, 150])

    # Per-country and per-match-count for best IDF strategy
    best_idf = 'IDF-N+A+D(2/1/2)'
    print_by_country(all_results, best_idf, cap=50)
    print_by_country(all_results, best_idf, cap=None)
    print_by_n_match(all_results, best_idf, cap=50)

    # Cross-script recall
    cs_show_caps = [50, 100]
    print_crossscript(
        {sn: cs_results[sn] for sn in key_strategies if sn in cs_results},
        cs_show_caps
    )

    # Query timing
    print("\n--- Query timing (total for all dev entities) ---")
    for sn, t in query_times.items():
        print(f"  {sn:<30}: {t:5.1f}s  ({t/len(dev_df)*1000:.2f} ms/entity)")

    scale = 1_730_000 / len(dev_df) * (1.0 / idx_frac)
    print("\n--- Estimated production runtime (1.73M S1, full 10M index) ---")
    for sn, t in query_times.items():
        est = t * scale / 60
        print(f"  {sn:<30}: ~{est:.0f} min")

    # ------------------------------------------------------------------
    # Summary comparison
    # ------------------------------------------------------------------
    print("\n" + "="*70)
    print("PHASE 2 SUMMARY")
    print("="*70)

    print("\n[Blocking recall — was true match in candidate pool at all?]")
    for sn in all_results:
        r = all_results[sn].get(None, {}).get('recall', float('nan'))
        print(f"  {sn:<30}: blocking_recall={r:.4f}")

    print("\n[Ranking recall — top-K improvement vs Phase 1 baseline]")
    p1_base = 'P1-N+A+D(2/1/2)'
    idf_best = 'IDF-N+A+D(2/1/2)'
    for cap in [50, 100, 150]:
        r_p1  = all_results.get(p1_base, {}).get(cap, {}).get('recall', float('nan'))
        r_idf = all_results.get(idf_best, {}).get(cap, {}).get('recall', float('nan'))
        delta = r_idf - r_p1
        print(f"  cap={cap:>3}: P1={r_p1:.4f}  IDF={r_idf:.4f}  "
              f"Δ={delta:+.4f} ({'↑' if delta > 0 else '↓'})")

    # Select recommended final configuration for Phase 3
    print("\n[Recommendation for Phase 3]")
    # Find strategy with best ranking recall at cap=100 (balance of recall vs candidates)
    best_sn   = None
    best_r100 = -1.0
    for sn in all_results:
        r = all_results[sn].get(100, {}).get('recall', -1.0)
        if r > best_r100:
            best_r100 = r
            best_sn   = sn

    m_best_50  = all_results.get(best_sn, {}).get(50, {})
    m_best_100 = all_results.get(best_sn, {}).get(100, {})
    m_best_nc  = all_results.get(best_sn, {}).get(None, {})
    cs_50      = cs_results.get(best_sn, {}).get(50, (float('nan'), 0, 0, 0))
    cs_100     = cs_results.get(best_sn, {}).get(100, (float('nan'), 0, 0, 0))

    print(f"\n  Recommended configuration: {best_sn}")
    print(f"  Blocking recall (uncapped): {m_best_nc.get('recall', 0):.4f}")
    print(f"  Ranking recall @ cap=50  : {m_best_50.get('recall', 0):.4f}  "
          f"(P1 baseline: {all_results.get(p1_base,{}).get(50,{}).get('recall',0):.4f})")
    print(f"  Ranking recall @ cap=100 : {m_best_100.get('recall', 0):.4f}  "
          f"(P1 baseline: {all_results.get(p1_base,{}).get(100,{}).get('recall',0):.4f})")
    print(f"  Mean candidates @ cap=50 : {m_best_50.get('mean_cands', 0):.1f}")
    print(f"  P95  candidates @ cap=50 : {m_best_50.get('p95_cands', 0):.0f}")
    print(f"  Cross-script recall @50  : {cs_50[0]:.4f}  (n_entities={cs_50[1]:,})")
    print(f"  Cross-script recall @100 : {cs_100[0]:.4f}")
    print(f"\n  Note: Phase 3 will train a LightGBM reranker on top of these candidates.")
    print(f"        Final submission cap will be determined by reranker precision.")


if __name__ == '__main__':
    main()

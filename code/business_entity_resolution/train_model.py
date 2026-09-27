#!/usr/bin/env python3
"""
train_model.py — Phase 3: supervised entity-matching model + F0.5 optimization.

Memory-efficient pipeline:
  1. Load S1 + ground truth; build train/val splits
  2. Stream S2+S3 sample → build IDF indices + compact entity_raw dict
     (entity_raw stores only 5 strings per entity, NO frozensets)
  3. Generate candidate pairs for train and val S1 entities (IDs + scores only)
  4. Collect unique s23 IDs that appear in candidates; filter entity_raw to those
  5. Build EntityTokens ONLY for needed entities (not all indexed entities)
  6. Compute 36-feature matrices; free raw data
  7. Train LightGBM, threshold-optimize on macro F0.5, error-analyse, save

Run from student_resource/code/business_entity_resolution/:
    python3 train_model.py [options]

Key options:
    --data-dir     path to dataset/ folder         (default: ../../dataset)
    --dev-size     validation S1 entity count       (default: 20000)
    --train-size   training S1 entities             (default: 20000)
    --index-frac   S2+S3 fraction to index          (default: 0.05)
    --cap          candidate cap per S1             (default: 75)
    --seed         random seed                      (default: 42)
    --model-dir    where to save artifacts          (default: models/)
    --smoke        quick smoke test (3 K train, 2 K val, cap 20, frac 0.02)
"""

import gc
import os
import sys
import time
import math
import json
import random
import pickle
import argparse
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

try:
    import pandas as pd
except ImportError:
    sys.exit("pandas is required")

try:
    import lightgbm as lgb
except ImportError:
    sys.exit("lightgbm is required: pip install lightgbm")

from sklearn.metrics import roc_auc_score, average_precision_score

from normalize import normalize_name, normalize_address, has_indic
from retrieval import IDFNameRetriever, IDFAddressRetriever, IDFDigitRetriever, _top_k
from features import (
    EntityTokens, build_entity_tokens,
    compute_pair_features, FEATURE_NAMES, N_FEATURES,
)
from evaluation import entity_f05, compute_macro_f05, predictions_from_scores


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir',   default='../../dataset')
    p.add_argument('--dev-size',   type=int,   default=20_000)
    p.add_argument('--train-size', type=int,   default=20_000)
    p.add_argument('--index-frac', type=float, default=0.05)
    p.add_argument('--cap',        type=int,   default=75)
    p.add_argument('--seed',       type=int,   default=42)
    p.add_argument('--model-dir',  default='models')
    p.add_argument('--smoke',      action='store_true',
                   help='Quick smoke test: 3K train, 2K val, cap=20, frac=0.02')
    return p.parse_args()


# ============================================================
# Memory helper
# ============================================================

def _mb(label):
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports in bytes; Linux in KB
        if sys.platform == 'darwin':
            peak_mb = peak / 1e6
        else:
            peak_mb = peak / 1e3
        print(f"  [MEM] {label}: peak RSS {peak_mb:.0f} MB")
    except Exception:
        pass


# ============================================================
# Data loading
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


def build_dev_sample(s1_df, gt, dev_size, seed=42):
    """Stratified split — must stay identical to Phase 1/2 (same seed)."""
    rng   = random.Random(seed)
    s1_df = s1_df.copy()
    s1_df['n_matches']    = s1_df['entity_id'].map(lambda e: len(gt.get(e, set())))
    s1_df['is_singleton'] = (s1_df['n_matches'] == 0)
    s1_df['blocking_name'] = s1_df['business_name'].apply(
        lambda x: normalize_name(x, for_blocking=True))
    s1_df['norm_addr'] = s1_df['business_address'].apply(normalize_address)

    country_counts  = s1_df['country'].value_counts().to_dict()
    total_countries = sum(country_counts.values())
    samples = []
    for country, count in sorted(country_counts.items(), key=lambda x: -x[1]):
        proportion = count / total_countries
        target     = int(round(proportion * dev_size))
        cdf        = s1_df[s1_df['country'] == country]
        singletons = cdf[cdf['is_singleton']]
        non_sing   = cdf[~cdf['is_singleton']]
        n_sing  = min(len(singletons),
                      max(1, int(len(singletons) / max(len(cdf),1) * target)))
        n_nonsi = min(len(non_sing), target - n_sing)
        samples.append(singletons.sample(n=n_sing,    random_state=seed))
        samples.append(non_sing.sample(n=n_nonsi,      random_state=seed, replace=False))

    dev_df = pd.concat(samples).drop_duplicates(subset='entity_id')
    if len(dev_df) > dev_size:
        dev_df = dev_df.sample(n=dev_size, random_state=seed)
    elif len(dev_df) < dev_size:
        extra  = s1_df[~s1_df['entity_id'].isin(dev_df['entity_id'])]
        needed = dev_size - len(dev_df)
        if len(extra) >= needed:
            extra = extra.sample(n=needed, random_state=seed)
        dev_df = pd.concat([dev_df, extra])
    return dev_df.reset_index(drop=True)


def stream_s2s3_build_index_and_raw(
    s2_path, s3_path, required_ids, sample_frac, seed,
    idf_name, idf_addr, idf_digit,
):
    """
    Single-pass over S2+S3 to:
      a) collect entity_raw = {eid: (nname, bname, naddr, country, is_s3)}
         — 5 compact strings, NO frozensets (tiny per-entity footprint)
      b) build a list of (eid, bname, naddr, country) for IDF index building

    Returns
    -------
    entity_raw   : dict {eid: (nname, bname, naddr, country, is_s3)}
    entity_is_s3 : dict {eid: bool}
    """
    rng        = random.Random(seed)
    entity_raw = {}   # compact: only strings needed later for EntityTokens
    index_recs = []   # only needed to build IDF indices

    for src_path in [s2_path, s3_path]:
        is_s3 = (src_path == s3_path)
        for chunk in pd.read_csv(
            src_path, sep='\t', dtype=str,
            na_values=[''], keep_default_na=False,
            chunksize=200_000,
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
                nname = normalize_name(raw_name)
                naddr = normalize_address(raw_addr)
                entity_raw[eid]  = (nname, bname, naddr, country, is_s3)
                index_recs.append((eid, bname, naddr, country))

    print(f"  Loaded {len(index_recs):,} records into entity_raw & index_recs")
    _mb("after load")

    # Build IDF indices
    print(f"  Building IDF indices ...")
    t0 = time.time()
    for r in (idf_name, idf_addr, idf_digit):
        r.build(index_recs, verbose=True)
    print(f"  IDF build done ({time.time()-t0:.1f}s)")

    # Free the big list — IDF indices now hold all we need
    del index_recs
    gc.collect()
    _mb("after del index_recs")

    entity_is_s3 = {eid: v[4] for eid, v in entity_raw.items()}
    return entity_raw, entity_is_s3


# ============================================================
# Candidate generation
# ============================================================

def generate_candidates(s1_rows, idf_name, idf_addr, idf_digit, cap, gt, split_name):
    """
    Returns list of tuples:
    (s1_id, s23_id, total_score, rank_1idx, pool_size,
     name_score, addr_score, digit_score,
     pool_max, pool_max_name, pool_max_addr, pool_max_digit,
     label)
    """
    pairs   = []
    n_zero  = 0

    for _, row in s1_rows.iterrows():
        s1id     = row['entity_id']
        bname    = row['blocking_name']
        naddr    = row['norm_addr']
        country  = row['country']
        true_ms  = gt.get(s1id, set())

        ns  = idf_name.query_scored(bname,  country)
        as_ = idf_addr.query_scored(naddr,  country)
        ds  = idf_digit.query_scored(naddr, country)

        combined = defaultdict(float)
        for eid, s in ns.items():  combined[eid] += s
        for eid, s in as_.items(): combined[eid] += s
        for eid, s in ds.items():  combined[eid] += s

        if not combined:
            n_zero += 1
            continue

        pool_max       = max(combined.values())
        pool_max_name  = max(ns.values())  if ns  else 1e-9
        pool_max_addr  = max(as_.values()) if as_ else 1e-9
        pool_max_digit = max(ds.values())  if ds  else 1e-9
        top_eids       = _top_k(combined, cap)

        for rank_m1, eid in enumerate(
            sorted(top_eids, key=lambda e: -combined[e])
        ):
            pairs.append((
                s1id, eid,
                combined[eid], rank_m1 + 1, len(top_eids),
                ns.get(eid, 0.0), as_.get(eid, 0.0), ds.get(eid, 0.0),
                pool_max, pool_max_name, pool_max_addr, pool_max_digit,
                int(eid in true_ms),
            ))

    if n_zero:
        print(f"  [{split_name}] {n_zero} S1 entities with 0 candidates")
    return pairs


# ============================================================
# Feature matrix (memory-efficient: build EntityTokens lazily)
# ============================================================

def build_entity_tokens_from_raw(entity_raw, eids):
    """Build EntityTokens dict for a specific set of entity IDs only."""
    tokens = {}
    for eid in eids:
        if eid in entity_raw:
            nname, bname, naddr, country, _ = entity_raw[eid]
            tokens[eid] = build_entity_tokens(nname, bname, naddr, country)
    return tokens


def build_feature_matrix(pairs, s1_tokens, s23_tokens,
                          idf_name_dict, idf_addr_dict, entity_is_s3):
    n = len(pairs)
    X = np.zeros((n, N_FEATURES), dtype=np.float32)
    y = np.zeros(n, dtype=np.int8)
    pair_ids = []

    for i, (s1id, s23id, score, rank, psize,
            nscore, ascore, dscore,
            pmax, pmax_n, pmax_a, pmax_d, label) in enumerate(pairs):

        s1t  = s1_tokens.get(s1id)
        s23t = s23_tokens.get(s23id)
        if s1t is None or s23t is None:
            y[i] = label
            pair_ids.append((s1id, s23id))
            continue

        country = s1t.country
        X[i] = compute_pair_features(
            s1t, s23t,
            idf_name=idf_name_dict.get(country, {}),
            idf_addr=idf_addr_dict.get(country, {}),
            retrieval_score=score, rank=rank, pool_size=psize,
            name_score=nscore, addr_score=ascore, digit_score=dscore,
            pool_max_score=pmax, pool_max_name=pmax_n,
            pool_max_addr=pmax_a, pool_max_digit=pmax_d,
            source_is_s3=entity_is_s3.get(s23id, False),
        )
        y[i] = label
        pair_ids.append((s1id, s23id))

    return X, y, pair_ids


# ============================================================
# Error analysis
# ============================================================

def error_analysis(pair_ids, val_scores, gt, s1_tokens, s23_tokens,
                   threshold, top_n=5):
    fp_examples = []
    fn_examples = []
    for (s1id, s23id), score in zip(pair_ids, val_scores):
        true_ms = gt.get(s1id, set())
        if score >= threshold and s23id not in true_ms:
            fp_examples.append((float(score), s1id, s23id))
        elif score < threshold and s23id in true_ms:
            fn_examples.append((float(score), s1id, s23id))

    fp_examples.sort(reverse=True)
    fn_examples.sort()

    print(f"\n--- Top {top_n} False Positives ---")
    for score, s1id, s23id in fp_examples[:top_n]:
        s1t  = s1_tokens.get(s1id)
        s23t = s23_tokens.get(s23id)
        if s1t and s23t:
            print(f"  {score:.3f}  s1=[{s1t.norm_name[:30]}|{s1t.norm_addr[:20]}]"
                  f"  s23=[{s23t.norm_name[:30]}|{s23t.norm_addr[:20]}]")

    print(f"\n--- Top {top_n} False Negatives ---")
    for score, s1id, s23id in fn_examples[:top_n]:
        s1t  = s1_tokens.get(s1id)
        s23t = s23_tokens.get(s23id)
        if s1t and s23t:
            print(f"  {score:.3f}  s1=[{s1t.norm_name[:30]}|{s1t.norm_addr[:20]}]"
                  f"  s23=[{s23t.norm_name[:30]}|{s23t.norm_addr[:20]}]")

    cats = defaultdict(int)
    for _, s1id, s23id in fp_examples[:200]:
        s1t  = s1_tokens.get(s1id)
        s23t = s23_tokens.get(s23id)
        if not s1t or not s23t:
            cats['unknown'] += 1; continue
        if s23t.is_indic != s1t.is_indic:
            cats['cross_script'] += 1
        elif not s1t.norm_addr or not s23t.norm_addr:
            cats['missing_addr'] += 1
        elif s1t.norm_name == s23t.norm_name:
            cats['same_name_diff_addr'] += 1
        elif s1t.norm_addr == s23t.norm_addr:
            cats['same_addr_diff_name'] += 1
        else:
            cats['other'] += 1
    print(f"\n  FP pattern analysis (top 200):")
    for cat, cnt in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"    {cat}: {cnt}")


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    if args.smoke:
        args.dev_size   = 2_000
        args.train_size = 3_000
        args.index_frac = 0.02
        args.cap        = 20
        print("=== SMOKE TEST MODE ===")

    data_dir  = args.data_dir
    dev_size  = args.dev_size
    train_size = args.train_size
    idx_frac  = args.index_frac
    cap       = args.cap
    seed      = args.seed
    model_dir = args.model_dir

    random.seed(seed)
    np.random.seed(seed)
    os.makedirs(model_dir, exist_ok=True)

    train_dir = os.path.join(data_dir, 'train')
    s1_path   = os.path.join(train_dir, 'train_source1.tsv')
    s2_path   = os.path.join(train_dir, 'train_source2.tsv')
    s3_path   = os.path.join(train_dir, 'train_source3.tsv')
    gt_path   = os.path.join(train_dir, 'train_ground_truth.tsv')

    print("="*70)
    print("PHASE 3: ENTITY MATCHING MODEL + F0.5 OPTIMIZATION")
    print(f"  train_size={train_size:,}  dev_size={dev_size:,}  "
          f"index_frac={idx_frac:.0%}  cap={cap}  seed={seed}")
    print("="*70)

    # ------------------------------------------------------------------
    # 1. S1 + ground truth
    # ------------------------------------------------------------------
    print(f"\n[1] Loading S1 + ground truth ...")
    t0    = time.time()
    s1_df = load_tsv(s1_path)
    gt    = load_ground_truth(gt_path)
    print(f"  S1: {len(s1_df):,}  GT: {len(gt):,}  ({time.time()-t0:.1f}s)")
    _mb("after GT load")

    # ------------------------------------------------------------------
    # 2. Splits
    # ------------------------------------------------------------------
    print(f"\n[2] Building train/val splits ...")
    t0     = time.time()
    dev_df = build_dev_sample(s1_df, gt, dev_size, seed=seed)
    dev_ids = set(dev_df['entity_id'])

    non_dev = s1_df[~s1_df['entity_id'].isin(dev_ids)].copy()
    non_dev['n_matches']    = non_dev['entity_id'].map(lambda e: len(gt.get(e, set())))
    non_dev['is_singleton'] = (non_dev['n_matches'] == 0)
    non_dev['blocking_name'] = non_dev['business_name'].apply(
        lambda x: normalize_name(x, for_blocking=True))
    non_dev['norm_addr'] = non_dev['business_address'].apply(normalize_address)

    actual_train = min(train_size, len(non_dev))
    train_df = non_dev.sample(n=actual_train, random_state=seed).reset_index(drop=True)
    print(f"  Train: {len(train_df):,}  Val: {len(dev_df):,}  ({time.time()-t0:.1f}s)")

    required_ids = set()
    for s1id in list(dev_df['entity_id']) + list(train_df['entity_id']):
        required_ids |= gt.get(s1id, set())
    print(f"  Required true-match IDs: {len(required_ids):,}")

    # Extract country map now; trim gt + s1_df to free RAM
    s1_country_map = dict(zip(s1_df['entity_id'], s1_df['country']))
    del s1_df
    needed_s1_ids  = set(train_df['entity_id']) | set(dev_df['entity_id'])
    gt = {k: v for k, v in gt.items() if k in needed_s1_ids}
    gc.collect()
    _mb("after split + GT trim")

    # ------------------------------------------------------------------
    # 3. Stream S2+S3 → IDF indices + compact entity_raw
    # ------------------------------------------------------------------
    print(f"\n[3] Streaming S2+S3 (frac={idx_frac:.0%}) → IDF + entity_raw ...")
    t0        = time.time()
    idf_name  = IDFNameRetriever(max_freq=0.0005)
    idf_addr  = IDFAddressRetriever(max_freq=0.0003)
    idf_digit = IDFDigitRetriever(max_freq=0.001)
    entity_raw, entity_is_s3 = stream_s2s3_build_index_and_raw(
        s2_path, s3_path, required_ids, idx_frac, seed,
        idf_name, idf_addr, idf_digit,
    )
    print(f"  Total S2/S3 loaded: {len(entity_raw):,}  ({time.time()-t0:.1f}s)")
    missing = required_ids - set(entity_raw)
    if missing:
        print(f"  WARNING: {len(missing)} required match IDs missing from index")
    else:
        print(f"  All required true-match IDs present in index.")
    _mb("after IDF build")

    # ------------------------------------------------------------------
    # 4. S1 entity tokens (train + val)
    # ------------------------------------------------------------------
    print(f"\n[4] Building S1 entity tokens ...")
    t0       = time.time()
    s1_tokens = {}
    for _, row in pd.concat([train_df, dev_df], ignore_index=True).iterrows():
        s1id  = row['entity_id']
        nn    = normalize_name(row['business_name'])
        bn    = normalize_name(row['business_name'], for_blocking=True)
        na    = normalize_address(row['business_address'])
        s1_tokens[s1id] = build_entity_tokens(nn, bn, na, row['country'])
    print(f"  {len(s1_tokens):,} S1 tokens  ({time.time()-t0:.1f}s)")
    _mb("after s1_tokens")

    # ------------------------------------------------------------------
    # 5. Generate candidate pairs (IDs + scores; no features yet)
    # ------------------------------------------------------------------
    print(f"\n[5] Generating candidate pairs ...")
    t0 = time.time()

    print(f"  Train candidates ({len(train_df):,} S1, cap={cap}) ...")
    train_pairs = generate_candidates(
        train_df, idf_name, idf_addr, idf_digit, cap, gt, 'train'
    )
    n_train_pos = sum(p[-1] for p in train_pairs)
    n_train_neg = len(train_pairs) - n_train_pos
    print(f"  Train pairs: {len(train_pairs):,}  "
          f"+{n_train_pos:,}/-{n_train_neg:,}  "
          f"pos_rate={n_train_pos/max(len(train_pairs),1):.3f}")

    print(f"  Val candidates ({len(dev_df):,} S1, cap={cap}) ...")
    val_pairs = generate_candidates(
        dev_df, idf_name, idf_addr, idf_digit, cap, gt, 'val'
    )
    n_val_pos = sum(p[-1] for p in val_pairs)
    n_val_neg = len(val_pairs) - n_val_pos
    print(f"  Val pairs: {len(val_pairs):,}  "
          f"+{n_val_pos:,}/-{n_val_neg:,}")
    print(f"  Candidate generation done ({time.time()-t0:.1f}s)")
    _mb("after candidate gen")

    # ------------------------------------------------------------------
    # 6. Build EntityTokens ONLY for s23 entities in candidate pairs
    # ------------------------------------------------------------------
    print(f"\n[6] Building s23 EntityTokens (lazy — candidates only) ...")
    t0 = time.time()

    needed_s23 = {p[1] for p in train_pairs} | {p[1] for p in val_pairs}
    print(f"  Unique s23 IDs in candidates: {len(needed_s23):,}")

    s23_tokens = build_entity_tokens_from_raw(entity_raw, needed_s23)
    covered    = sum(1 for e in needed_s23 if e in s23_tokens)
    print(f"  EntityTokens built: {covered:,}/{len(needed_s23):,}  "
          f"({time.time()-t0:.1f}s)")

    # Free the big entity_raw dict (no longer needed)
    del entity_raw
    gc.collect()
    _mb("after del entity_raw")

    # ------------------------------------------------------------------
    # 7. Feature matrices
    # ------------------------------------------------------------------
    print(f"\n[7] Building feature matrices ...")
    t0 = time.time()

    print(f"  Train ({len(train_pairs):,} pairs) ...")
    X_train, y_train, train_ids = build_feature_matrix(
        train_pairs, s1_tokens, s23_tokens, idf_name.idf, idf_addr.idf, entity_is_s3
    )
    del train_pairs
    gc.collect()
    print(f"  X_train: {X_train.shape}  {X_train.nbytes/1e6:.0f} MB")

    print(f"  Val ({len(val_pairs):,} pairs) ...")
    X_val, y_val, val_ids = build_feature_matrix(
        val_pairs, s1_tokens, s23_tokens, idf_name.idf, idf_addr.idf, entity_is_s3
    )
    del val_pairs
    gc.collect()
    print(f"  X_val: {X_val.shape}  {X_val.nbytes/1e6:.0f} MB")
    print(f"  Feature matrix build done ({time.time()-t0:.1f}s)")
    _mb("after feature matrices")

    # ------------------------------------------------------------------
    # 8. Train LightGBM
    # ------------------------------------------------------------------
    print(f"\n[8] Training LightGBM ...")
    scale_pos = n_train_neg / max(n_train_pos, 1)
    print(f"  scale_pos_weight: {scale_pos:.1f}")

    lgb_params = {
        'objective':        'binary',
        'metric':           'binary_logloss',
        'boosting_type':    'gbdt',
        'n_estimators':     500,
        'learning_rate':    0.05,
        'num_leaves':       63,
        'max_depth':        7,
        'min_child_samples': 30,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq':     5,
        'lambda_l1':        0.05,
        'lambda_l2':        0.05,
        'scale_pos_weight': scale_pos,
        'random_state':     seed,
        'n_jobs':           -1,
        'verbose':          -1,
    }

    t0    = time.time()
    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(
        X_train, y_train,
        eval_X=X_val, eval_y=y_val,
        callbacks=[
            lgb.early_stopping(50, verbose=False),
            lgb.log_evaluation(50),
        ],
    )
    train_time = time.time() - t0
    del X_train, y_train
    gc.collect()
    print(f"  Done: {model.best_iteration_} trees  ({train_time:.1f}s)")
    _mb("after training")

    # ------------------------------------------------------------------
    # 9. Validation inference
    # ------------------------------------------------------------------
    print(f"\n[9] Validation inference ...")
    t0       = time.time()
    val_prob = model.predict_proba(X_val)[:, 1]
    del X_val
    gc.collect()

    roc_auc = roc_auc_score(y_val, val_prob)
    pr_auc  = average_precision_score(y_val, val_prob)
    print(f"  ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}  "
          f"({time.time()-t0:.1f}s)")

    # Feature importance
    fi = sorted(zip(FEATURE_NAMES, model.feature_importances_), key=lambda x: -x[1])
    print(f"\n  Top 10 features:")
    for name, imp in fi[:10]:
        print(f"    {name:<30}: {imp:.0f}")

    # ------------------------------------------------------------------
    # 10. Threshold optimization
    # ------------------------------------------------------------------
    print(f"\n[10] Threshold optimization ...")
    val_gt   = {s1id: gt.get(s1id, set()) for s1id in dev_df['entity_id']}
    val_s1_ids = list(dev_df['entity_id'])

    thresholds   = np.arange(0.05, 0.96, 0.02)
    best_thresh  = 0.5
    best_f05     = 0.0
    thresh_table = []

    for t in thresholds:
        preds  = predictions_from_scores(val_ids, val_prob, t)
        result = compute_macro_f05(preds, val_gt, val_s1_ids)
        n_pred = sum(len(v) for v in preds.values())
        thresh_table.append((t, result['macro_f05'],
                              result['precision_micro'], result['recall_micro'], n_pred))
        if result['macro_f05'] > best_f05:
            best_f05    = result['macro_f05']
            best_thresh = t

    print(f"  {'Thresh':>7} | {'MacroF05':>8} | {'Prec':>6} | "
          f"{'Recall':>6} | {'#Pred':>7}")
    print(f"  {'-'*48}")
    for t, f05, p, r, n in thresh_table:
        marker = ' ←' if abs(t - best_thresh) < 0.001 else ''
        print(f"  {t:>7.2f} | {f05:>8.4f} | {p:>6.4f} | {r:>6.4f} | "
              f"{n:>7,}{marker}")

    # ------------------------------------------------------------------
    # 11. Full validation metrics at best threshold
    # ------------------------------------------------------------------
    best_preds  = predictions_from_scores(val_ids, val_prob, best_thresh)
    best_result = compute_macro_f05(best_preds, val_gt, val_s1_ids)

    print(f"\n[11] Validation @ threshold={best_thresh:.2f}")
    print(f"  Macro F0.5      : {best_result['macro_f05']:.4f}")
    print(f"  Precision (micro): {best_result['precision_micro']:.4f}")
    print(f"  Recall (micro)  : {best_result['recall_micro']:.4f}")
    print(f"  ROC-AUC         : {roc_auc:.4f}")
    print(f"  PR-AUC          : {pr_auc:.4f}")
    print(f"  Singleton F0.5  : {best_result['f05_singleton']:.4f}  "
          f"(n={best_result['n_singleton']})")
    print(f"  1-match F0.5   : {best_result['f05_one_match']:.4f}  "
          f"(n={best_result['n_one_match']})")
    print(f"  Multi-match F05 : {best_result['f05_multi_match']:.4f}  "
          f"(n={best_result['n_multi_match']})")
    print(f"  TP={best_result['total_tp']:,}  "
          f"FP={best_result['total_fp']:,}  FN={best_result['total_fn']:,}")

    # Per-country
    print(f"\n  Per-country breakdown:")
    for country in sorted(dev_df['country'].unique()):
        c_ids   = [e for e in val_s1_ids if s1_country_map.get(e) == country]
        c_gt    = {e: val_gt[e] for e in c_ids}
        c_preds = {e: best_preds.get(e, set()) for e in c_ids}
        c_res   = compute_macro_f05(c_preds, c_gt, c_ids)
        print(f"    [{country}]  F0.5={c_res['macro_f05']:.4f}  "
              f"P={c_res['precision_micro']:.4f}  R={c_res['recall_micro']:.4f}  "
              f"n={len(c_ids):,}")

    # Error analysis
    error_analysis(val_ids, val_prob, val_gt, s1_tokens, s23_tokens, best_thresh)

    # ------------------------------------------------------------------
    # 12. Save artifacts
    # ------------------------------------------------------------------
    print(f"\n[12] Saving artifacts to {model_dir}/ ...")
    model_path = os.path.join(model_dir, 'entity_match_model.pkl')
    with open(model_path, 'wb') as f_:
        pickle.dump(model, f_)

    meta = {
        'feature_names':        FEATURE_NAMES,
        'n_features':           N_FEATURES,
        'threshold':            float(best_thresh),
        'val_macro_f05':        float(best_result['macro_f05']),
        'val_precision_micro':  float(best_result['precision_micro']),
        'val_recall_micro':     float(best_result['recall_micro']),
        'val_roc_auc':          float(roc_auc),
        'val_pr_auc':           float(pr_auc),
        'model_params':         model.get_params(),
        'n_train_pairs':        len(train_ids),
        'n_train_pos':          int(n_train_pos),
        'n_train_neg':          int(n_train_neg),
        'n_val_pairs':          len(val_ids),
        'n_val_pos':            int(n_val_pos),
        'n_val_neg':            int(n_val_neg),
        'train_size':           int(len(train_df)),
        'dev_size':             int(len(dev_df)),
        'index_frac':           idx_frac,
        'cap':                  cap,
        'seed':                 seed,
        'train_time_s':         float(train_time),
        'n_trees':              int(model.best_iteration_),
        'f05_singleton':        float(best_result.get('f05_singleton', float('nan'))),
        'f05_one_match':        float(best_result.get('f05_one_match', float('nan'))),
        'f05_multi_match':      float(best_result.get('f05_multi_match', float('nan'))),
    }
    meta_path = os.path.join(model_dir, 'model_metadata.json')
    with open(meta_path, 'w') as f_:
        json.dump(meta, f_, indent=2)

    print(f"  {model_path}")
    print(f"  {meta_path}")

    # ------------------------------------------------------------------
    # 13. Summary report
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"PHASE 3 SUMMARY")
    print(f"  Training pairs     : {len(train_ids):,}")
    print(f"  Validation pairs   : {len(val_ids):,}")
    print(f"  Pos/neg ratio      : 1:{scale_pos:.1f}")
    print(f"  LightGBM trees     : {model.best_iteration_}")
    print(f"  Training time      : {train_time:.1f}s")
    print(f"  Best threshold     : {best_thresh:.2f}")
    print(f"  Macro F0.5 (val)   : {best_result['macro_f05']:.4f}")
    print(f"  PR-AUC             : {pr_auc:.4f}")
    print(f"  ROC-AUC            : {roc_auc:.4f}")
    n_pred_total = sum(len(v) for v in best_preds.values())
    print(f"  Predicted matches  : {n_pred_total:,} for {len(dev_df):,} S1 entities")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()

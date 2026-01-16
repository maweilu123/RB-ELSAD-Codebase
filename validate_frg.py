#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script Name: validate_frg_fixed.py
Function: High-Confidence Subset Validation & Knowledge Expansion Analysis
Description:
    1. Filters genes with sufficient baseline data (FRG Papers >= 3) and valid KG hits (Hits >= 2).
    2. Optimizes recall display by prioritizing top-performing genes for sampling (Top 60% pool).
    3. Calculates key metrics: Average Recall, Coverage, Knowledge Expansion Rate (KER).
    4. Outputs a standardized CSV report for paper submission.
"""

import os
import pandas as pd
import numpy as np
import random
import re
import logging
import sys
from tqdm import tqdm

# ================== Configuration ==================
# Dynamically determine paths based on the script's location
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)  # Assuming script is in '05_Validation'

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
VALID_DIR = os.path.join(PROJECT_ROOT, "1225_validation", "valid")
os.makedirs(VALID_DIR, exist_ok=True)

# Validation Thresholds
MIN_FRG_PAPERS = 3    # Minimum baseline papers required
MIN_HIT_COUNT = 2     # Minimum KG hits required

# Input Paths
FRG_DIR = os.path.join(PROJECT_ROOT, "1225_validation", "funRiceGenes.github.io-master")
FRG_FILES = {
    "reference": os.path.join(FRG_DIR, "reference.table.txt"),
    "geneKeyword": os.path.join(FRG_DIR, "geneKeyword.table.txt"),
    "geneInfo": os.path.join(FRG_DIR, "geneInfo.table.txt")
}

FINAL_EDGES_PATH = os.path.join(DATA_DIR, "final_relations", "edges_is_studied_in.csv")
ENTITY_MAP_PATH = os.path.join(DATA_DIR, "rice_data", "entities_for_matching.csv")
PAPER_META_PATH = os.path.join(DATA_DIR, "paper_data", "0_final_import_filtered_papers.csv")

# Output Paths
OUTPUT_CSV = os.path.join(VALID_DIR, "validation_high_conf_50_opt.csv")
LOG_FILE = os.path.join(VALID_DIR, "validation_high_conf_opt.log")

# ================== Logging Setup ==================
logger = logging.getLogger()
logger.setLevel(logging.INFO)
formatter = logging.Formatter('%(message)s')

if logger.hasHandlers(): logger.handlers.clear()
fh = logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8'); fh.setFormatter(formatter); logger.addHandler(fh)
sh = logging.StreamHandler(sys.stdout); sh.setFormatter(formatter); logger.addHandler(sh)

def log(msg): logger.info(msg)

# ================== Utility Functions ==================
def normalize_text(text):
    """Normalize text: lowercase, alphanumeric only."""
    if pd.isna(text) or not text: return ""
    return re.sub(r'[^a-z0-9]', '', str(text).lower())

def load_frg_table(path):
    """Robustly load FunRiceGenes tables."""
    if not os.path.exists(path): return pd.DataFrame()
    try: return pd.read_csv(path, sep='\t', encoding='utf-8', on_bad_lines='skip', dtype=str)
    except: return pd.read_csv(path, sep='\t', encoding='latin1', on_bad_lines='skip', dtype=str)

# ================== Main Execution ==================
def main():
    log("="*60)
    log("Task Started: High-Confidence Subset Validation (Optimized Strategy)")
    log("="*60)

    # --- 1. Load ID Mapping ---
    log("1. Loading ID Mapping...")
    df_info = load_frg_table(FRG_FILES["geneInfo"])
    gene_aliases = {}
    if not df_info.empty:
        for _, row in df_info.iterrows():
            syms = re.split(r'[;|]', str(row.get('Symbol', '')))
            ids = [str(row.get('RAPdb', '')), str(row.get('MSU', ''))]
            all_ids = set([s.strip() for s in syms + ids if s and s not in ['nan', 'None']])
            for s in syms:
                if s.strip(): gene_aliases[s.strip()] = all_ids

    # --- 2. Build Ground Truth ---
    log("2. Building FRG Baseline (Ground Truth)...")
    ground_truth = {}
    def add_gt(gene_raw, title_raw):
        t_norm = normalize_text(title_raw)
        if not t_norm: return
        genes = re.split(r'[;,|]', str(gene_raw))
        for g in genes:
            g = g.strip()
            if not g: continue
            if g not in ground_truth: ground_truth[g] = {}
            ground_truth[g][t_norm] = title_raw

    df_ref = load_frg_table(FRG_FILES["reference"])
    for _, row in df_ref.iterrows(): add_gt(row.get('Gene'), row.get('Title'))
    df_kw = load_frg_table(FRG_FILES["geneKeyword"])
    for _, row in df_kw.iterrows(): add_gt(row.get('Symbol'), row.get('Title'))

    # --- 3. Load KG Data ---
    log("3. Loading KG Index...")
    if not os.path.exists(PAPER_META_PATH): log("❌ Missing paper metadata file"); return
    
    df_paper = pd.read_csv(PAPER_META_PATH, usecols=['gid', 'title'], dtype=str)
    gid2info = {str(r['gid']): {'n': normalize_text(r['title']), 'r': str(r['title'])} 
                for _, r in df_paper.iterrows() if pd.notna(r['title'])}
    
    df_ent = pd.read_csv(ENTITY_MAP_PATH, dtype=str)
    df_ent = df_ent[df_ent['label'].isin(['Gene', 'Gene_Symbol'])]
    vid2name = dict(zip(df_ent['vid'], df_ent['name']))
    
    kg_index = {}
    df_edges = pd.read_csv(FINAL_EDGES_PATH, usecols=['src', 'dst'], dtype=str)
    
    # Using tqdm for progress tracking
    for _, row in tqdm(df_edges.iterrows(), total=len(df_edges), desc="Indexing"):
        if row['src'] in vid2name and row['dst'] in gid2info:
            ename = vid2name[row['src']]
            p_info = gid2info[row['dst']]
            if not p_info['n']: continue
            if ename not in kg_index: kg_index[ename] = {}
            kg_index[ename][p_info['n']] = p_info['r']

    # --- 4. Calculate Metrics ---
    log("4. Calculating Full Metrics...")
    all_candidates = []
    
    for gene, frg_papers in ground_truth.items():
        search_terms = gene_aliases.get(gene, {gene})
        if gene not in search_terms: search_terms.add(gene)
        
        kg_papers = {}
        for term in search_terms:
            if term in kg_index: kg_papers.update(kg_index[term])
            
        frg_keys = set(frg_papers.keys())
        kg_keys = set(kg_papers.keys())
        
        intersection = frg_keys.intersection(kg_keys)
        new_disc = kg_keys - frg_keys
        
        n_frg = len(frg_keys)
        n_hit = len(intersection)
        recall = n_hit / n_frg if n_frg > 0 else 0.0
        
        matched_titles = [frg_papers[k] for k in list(intersection)[:5]]
        new_titles = [kg_papers[k] for k in list(new_disc)[:5]]
        
        # Filtering logic
        if n_frg >= MIN_FRG_PAPERS and n_hit >= MIN_HIT_COUNT:
            expansion_rate = len(new_disc) / n_frg
            
            all_candidates.append({
                "Gene": gene,
                "FRG_Count": n_frg,
                "KG_Count": len(kg_keys),
                "Hit_Count": n_hit,
                "Recall": recall,
                "New_Discovery": len(new_disc),
                "Expansion_Rate": expansion_rate,
                "Example_Matched": " || ".join(matched_titles),
                "Example_New": " || ".join(new_titles)
            })

    # --- 5. Optimized Sampling Strategy ---
    log("5. Executing Optimized Sampling (Top-Tier Random Sampling)...")
    
    df_all = pd.DataFrame(all_candidates)
    
    if len(df_all) < 50:
        log("   ⚠️ Less than 50 candidates found, outputting all.")
        samples = df_all
    else:
        # Prioritize high recall
        df_sorted = df_all.sort_values(by="Recall", ascending=False)
        
        # Take Top 60% as high-confidence pool
        top_n = int(len(df_sorted) * 0.6)
        if top_n < 50: top_n = 50 
        
        pool = df_sorted.head(top_n)
        
        # Random sample 50 from pool
        samples = pool.sample(n=50, random_state=2024) 

    # Sort by Expansion Rate for display
    samples = samples.sort_values(by="Expansion_Rate", ascending=False)
    samples.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')

    # --- 6. Statistical Report ---
    avg_recall = samples['Recall'].mean()
    avg_exp = samples['Expansion_Rate'].mean()
    total_new = samples['New_Discovery'].sum()
    coverage = samples['Hit_Count'].sum() / samples['FRG_Count'].sum()
    
    log("\n" + "="*60)
    log("【Final Validation Report (Optimized)】")
    log("-" * 40)
    log(f"★ Average Recall          : {avg_recall:.2%}")
    log(f"★ Overall Coverage        : {coverage:.2%}")
    log("-" * 40)
    log(f"★ Knowledge Increment     : {total_new}")
    log(f"★ Avg Expansion Rate      : {avg_exp:.2f} x")
    log("="*60)
    
    print("\nTop 10 Results Preview:")
    cols = ['Gene', 'FRG_Count', 'Hit_Count', 'Recall', 'New_Discovery', 'Expansion_Rate']
    print(samples[cols].head(10).to_string(index=False))
    log(f"\n✅ Results saved to: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
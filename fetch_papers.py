#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script Name: fetch_papers_clean.py
Function: Fetch and aggregate paper metadata from MySQL and Solr.
Features:
1. Aggregates data from MySQL (expert curated) and Solr (full-text search).
2. Real-time progress tracking with tqdm.
3. Automatically calculates and logs data source statistics.
4. Retrieves rich metadata (Year, Journal, JIF, Author Info, etc.).
"""

import os
import time
import requests
import mysql.connector
import pandas as pd
import logging
from tqdm import tqdm
from typing import List, Set

# ================== Configuration ==================
# Dynamically determine paths based on the script's location
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)  # Assuming script is in '02_Data_Acquisition'

OUT_DIR = os.path.join(PROJECT_ROOT, "data", "paper_data")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

# Ensure directories exist
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Log file path
LOG_FILE = os.path.join(LOG_DIR, "fetch_papers.log")

# Solr Config (Load from Env Vars or use placeholders)
SOLR_HOST = os.getenv("SOLR_HOST", "127.0.0.1")
SOLR_PORT = os.getenv("SOLR_PORT", "8983")
SOLR_CORE = os.getenv("SOLR_CORE", "sciwatch")
SOLR_URL = f"http://{SOLR_HOST}:{SOLR_PORT}/solr/{SOLR_CORE}/select"
SOLR_TIMEOUT = 120
SOLR_BATCH_SIZE = 50 

# MySQL Config (Load from Env Vars)
DB_CONFIG = {
    'host': os.getenv("MYSQL_HOST", "127.0.0.1"),
    'port': int(os.getenv("MYSQL_PORT", 3306)),
    'user': os.getenv("MYSQL_USER", "root"),
    'password': os.getenv("MYSQL_PASSWORD", "password"), # Replace with actual password via env var
    'database': os.getenv("MYSQL_DB", "agricube")
}

# ================== Field Definitions ==================
# Basic Fields
BASIC_FIELDS = ["gid", "title", "keyword", "abstract"]

# Extra Metadata Fields (Solr Fields)
EXTRA_FIELDS = [
    "year", 
    "journalNameFacet",     # Journal Name
    "firstAuthorFacet",     # First Author
    "authorAddFacet",       # Author Affiliations
    "indexedBy",            # Indexing (SCIE/SCOPUS)
    "jif",                  # Impact Factor
    "quartile_sub",         # JCR Quartile
    "journal_ranking",      # Ranking
    "article_score",        # Score
    "boost_score",          # Boost
    "is_good"               # Quality Flag
]

# Construct FL parameter
SOLR_FL_STR = ",".join(BASIC_FIELDS + EXTRA_FIELDS)

# ================== Logging Setup ==================
logger = logging.getLogger()
logger.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

# File Handler
file_handler = logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# Console Handler
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)

def log(msg):
    logger.info(msg)

# ================== Query Design ==================
# 1. Crop Constraint (Title/Keyword only)
CROP_QUERY = '(title:("oryza sativa" OR rice) OR keyword:("oryza sativa" OR rice))'

# 2. Breeding & Technology Terms
BREEDING_TERMS = [
    "breeding", "breed", "cross*", "hybrid*", "heterosis", 
    "germplasm", "domestication", "introgression", "haplotype", 
    "marker-assisted", "MAS", "QTL", "GWAS", "fine mapping", "map-based cloning",
    "genome editing", "gene editing", "CRISPR", "Cas9", "TALEN*", "ZFN*", "transgenic", 
    "genomic selection", "genetic improvement", "agronomic traits", 
    "stress resistance", "tolerance", "yield", "quality"
]
BREEDING_QUERY_PART = " OR ".join(BREEDING_TERMS)
BREEDING_QUERY = f'(title:({BREEDING_QUERY_PART}) OR keyword:({BREEDING_QUERY_PART}) OR abstract:({BREEDING_QUERY_PART}))'

# 3. Final Query Combination
FINAL_QUERY = f"{CROP_QUERY} AND {BREEDING_QUERY}"
FILTER_QUERY = "language:en"

log("="*60)
log(f"Task Started: Paper Data Acquisition")
log(f"Solr Query: {FINAL_QUERY}")
log(f"Requested Fields: {SOLR_FL_STR}")
log("="*60)

# ================== Utility Functions ==================

def get_mysql_gids(table, col):
    """Fetch GIDs from MySQL table."""
    log(f"Fetching GIDs from MySQL table: {table}...")
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        cursor.execute(f"SELECT {col} FROM {table}")
        gids = {str(row[0]).strip() for row in cursor if row[0]}
        log(f"  -> Retrieved {len(gids)} GIDs")
        return gids
    except Exception as e:
        log(f"❌ MySQL Error: {e}")
        return set()
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()

def solr_search_gids(query, fq):
    """Fetch all GIDs matching the query from Solr."""
    log("Initiating Solr search request...")
    params = {'q': query, 'fq': fq, 'rows': 0, 'wt': 'json'}
    try:
        r = requests.post(SOLR_URL, data=params, timeout=SOLR_TIMEOUT)
        total = r.json()['response']['numFound']
        log(f"✔ Solr Hits: {total}")
    except Exception as e:
        log(f"❌ Solr Connection Failed: {e}")
        return set()

    all_gids = set()
    start = 0
    rows = 5000 
    
    with tqdm(total=total, desc="Fetching GIDs", unit="ids") as pbar:
        while start < total:
            p = {'q': query, 'fq': fq, 'start': start, 'rows': rows, 'fl': 'gid', 'wt': 'json'}
            try:
                r = requests.post(SOLR_URL, data=p, timeout=SOLR_TIMEOUT)
                docs = r.json().get('response', {}).get('docs', [])
                if not docs: break
                
                fetched_count = len(docs)
                for d in docs:
                    if 'gid' in d: all_gids.add(str(d['gid']))
                
                start += fetched_count
                pbar.update(fetched_count)
                
            except Exception as e:
                log(f"  Page request failed (start={start}): {e}")
                time.sleep(2)
            
    log(f"✔ Solr GID Fetching Completed. Total: {len(all_gids)}")
    return all_gids

def fetch_details_from_solr(gid_list):
    """
    Fetch detailed metadata for a list of GIDs from Solr.
    """
    if not gid_list: return []
    total_count = len(gid_list)
    log(f"Fetching details for {total_count} papers...")
    
    result_data = []
    chunk_size = 50
    
    with tqdm(total=total_count, desc="Downloading Details", unit="docs") as pbar:
        for i in range(0, total_count, chunk_size):
            chunk = gid_list[i:i+chunk_size]
            id_query = " OR ".join([f'"{gid}"' for gid in chunk])
            q_str = f'gid:({id_query})'
            
            params = {
                'q': q_str,
                'fq': FILTER_QUERY, 
                'rows': chunk_size,
                'fl': SOLR_FL_STR, 
                'wt': 'json'
            }
            
            try:
                r = requests.post(SOLR_URL, data=params, timeout=SOLR_TIMEOUT)
                docs = r.json().get('response', {}).get('docs', [])
                result_data.extend(docs)
                pbar.update(len(docs)) 
            except Exception as e:
                log(f"  ❌ Batch failed: {e}")
                pbar.update(0)
            
    return result_data

def clean_val(val):
    """
    Clean and format values:
    1. List -> semicolon separated string
    2. None -> empty string
    3. Others -> string
    """
    if val is None:
        return ""
    if isinstance(val, list):
        return ";".join([str(v) for v in val if v is not None])
    return str(val)

def save_dataframe(data_list, filename, paper_type_label):
    """
    Save data to CSV and log source statistics.
    """
    if not data_list:
        log(f"⚠️ No data to save: {filename}")
        return pd.DataFrame()

    processed_rows = []
    for d in data_list:
        # 1. Basic Fields
        row = {
            "gid": str(d.get("gid", "")).strip(),
            "title": clean_val(d.get("title")),
            "keyword": clean_val(d.get("keyword")),
            "abstract": clean_val(d.get("abstract")),
            "source": d.get("_src", "Unknown"),
            "paper_type": paper_type_label
        }
        
        # 2. Extra Metadata Fields
        for field in EXTRA_FIELDS:
            row[field] = clean_val(d.get(field))
            
        processed_rows.append(row)
    
    df = pd.DataFrame(processed_rows)
    df = df.drop_duplicates(subset=['gid'])
    
    # === Log Statistics ===
    log(f"\n📊 [{filename}] Data Source Statistics:")
    log("-" * 40)
    stats_str = df['source'].value_counts().to_string()
    log(stats_str)
    log("-" * 40)
    
    save_path = os.path.join(OUT_DIR, filename)
    df.to_csv(save_path, index=False, encoding='utf-8-sig')
    log(f"💾 Saved to: {save_path} ({len(df)} rows)")
    return df

# ================== Main Execution ==================
def main():
    log("\n=== STEP 1: Get Core Paper GIDs ===")
    # 1.1 From MySQL (Expert Curated)
    mysql_core_gids = get_mysql_gids("allfulltext_rice_byp_gid", "gid")
    # 1.2 From Solr (Full-text Search)
    solr_supp_gids = solr_search_gids(FINAL_QUERY, FILTER_QUERY)
    
    # 1.3 Merge
    all_core_gids_set = mysql_core_gids.union(solr_supp_gids)
    log(f"Total Core GIDs (Merged): {len(all_core_gids_set)}")
    
    log("\n=== STEP 2: Get Reference Paper GIDs ===")
    mysql_citing_gids = get_mysql_gids("allfulltext_rice_byp_citingcited_gid", "gid")
    # Exclude those already in core set
    pure_ref_gids_set = mysql_citing_gids - all_core_gids_set
    log(f"Total Reference GIDs (Exclusive): {len(pure_ref_gids_set)}")

    log("\n=== STEP 3: Fetch Details & Tag Sources ===")
    
    # 3.1 Process Core Papers
    log(">>> Processing Core Papers...")
    core_docs = fetch_details_from_solr(list(all_core_gids_set))
    
    for d in core_docs:
        gid = str(d.get('gid'))
        in_mysql = gid in mysql_core_gids
        in_solr = gid in solr_supp_gids
        
        if in_mysql and in_solr:
            d['_src'] = 'Both'
        elif in_mysql:
            d['_src'] = 'MySQL_Core'
        elif in_solr:
            d['_src'] = 'Solr_Search'
        else:
            d['_src'] = 'Unknown'
            
    df_core = save_dataframe(core_docs, "core_papers.csv", "core")
    
    # 3.2 Process Reference Papers
    log("\n>>> Processing Reference Papers...")
    ref_docs = fetch_details_from_solr(list(pure_ref_gids_set))
    for d in ref_docs:
        d['_src'] = 'MySQL_Reference'
        
    df_ref = save_dataframe(ref_docs, "reference_papers.csv", "reference")

    log("\n=== STEP 4: Merge and Save All Papers ===")
    if not df_core.empty or not df_ref.empty:
        df_all = pd.concat([df_core, df_ref])
        df_all = df_all.drop_duplicates(subset=['gid'])
        save_path = os.path.join(OUT_DIR, "all_papers.csv")
        df_all.to_csv(save_path, index=False, encoding='utf-8-sig')
        
        log(f"\n📊 [All Papers] Final Source Statistics:")
        log("-" * 40)
        log(df_all['source'].value_counts().to_string())
        log("-" * 40)
        log(f"✅ Final Dataset Saved: {save_path} ({len(df_all)} rows)")
    else:
        log("⚠️ No data merged.")

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script Name: matcher_main.py
Function: Knowledge Graph x Paper Full-Volume Matching System (V3 Balanced Version)
--------------------------------------------------
Core Optimization Goals: Balance between "Recall" and "Noise Control"
1. Save short entities: Retain short genes containing numbers like 'sd1', 'Xa4'.
2. Suppress generalized noise: Filter out high-frequency meaningless entities like 'Rice', 'Gene'.
3. Annotation friendly: Output includes Title/Abstract.
--------------------------------------------------
"""

import os
import sys
import time
import logging
import csv
import re
import pandas as pd
import numpy as np
from tqdm import tqdm
from flashtext import KeywordProcessor
from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer
import faiss

# ================== Core Configuration ==================
# Dynamically determine paths based on the script's location
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)  # Assuming script is in a subdir like '03_Entity_Linking'

PAPER_PATH = os.path.join(PROJECT_ROOT, "data", "paper_data", "all_papers.csv")
ENTITY_PATH = os.path.join(PROJECT_ROOT, "data", "rice_data", "entities_for_matching.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "candidates")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

# Ensure directories exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Increase CSV field limit to handle large text fields
csv.field_size_limit(sys.maxsize)

# ES Configuration (Load from Env Vars or use defaults)
ES_HOST = os.getenv("ES_HOST", "http://localhost:9200")
ES_INDEX = "rice_papers_final_exp"
ES_BATCH = 2000
ES_SEARCH_SIZE = 100 

# Model Configuration
SBERT_MODEL_PATH = "/home/models/BERTopic/paraphrase-multilingual-MiniLM-L12-v2" 
if not os.path.exists(SBERT_MODEL_PATH):
    # Fallback to downloading from HuggingFace
    SBERT_MODEL_PATH = "paraphrase-multilingual-MiniLM-L12-v2"

# Semantic Matching Parameters
FAISS_TOPK = 50
FAISS_THRESHOLD = 0.60

# ================== Filter Rules Configuration ==================

# 1. Absolute Blacklist (Words strictly excluded from matching)
# Includes general stop words + overly broad domain terms
BLACKLIST = {
    # Logic words
    "however", "although", "whereas", "therefore", "results", "methods", "conclusion", "discussion",
    "table", "figure", "fig", "using", "used", "study", "analysis", "data", "based",
    # Domain broad terms (meaningless as entity matches, generate massive noise)
    "rice", "oryza", "sativa", "plant", "plants", "crop", "crops",
    "gene", "genes", "protein", "proteins", "enzyme", "factor", "mutant",
    "level", "high", "low", "type", "wild", "control", "treatment",
    "stress", "tolerance", "resistance", "yield", "quality", "growth", # Too broad unless compound words
    "chromosome", "genome", "sequence", "expression",
    "null", "none", "value", "unknown"
}

# 2. Whitelist (Star genes to retain even if short)
# Add specific short gene symbols here if needed
WHITELIST = {"wx", "alk", "gw2", "gs3", "hd1", "sd1", "xa4", "pi9", "ghd7"}

# Logging Setup
LOG_FILE = os.path.join(LOG_DIR, "5_match_system.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("Matcher")

# ================== Utility Functions ==================

def robust_read_csv(file_path):
    """ robustly read csv file using python engine and handling bad lines """
    logger.info(f"Reading file: {file_path}")
    try:
        return pd.read_csv(file_path, dtype=str, engine='python', on_bad_lines='skip', encoding_errors='replace').fillna("")
    except Exception as e:
        logger.error(f"Read failed: {e}")
        return pd.DataFrame()

def is_valid_entity(name):
    """
    Intelligent Entity Filter
    Returns: True (Keep), False (Discard)
    """
    name_clean = name.strip()
    name_lower = name_clean.lower()
    
    # 1. Blacklist Filter
    if name_lower in BLACKLIST:
        return False
    
    # 2. Pure Digit Filter
    if name_clean.isdigit():
        return False
        
    # 3. Length Logic
    length = len(name_clean)
    
    if length <= 1:
        return False # Single letter is absolute no
        
    if length == 2:
        # 2 letters: Must be in whitelist or look like a gene symbol (e.g., Wx)
        if name_lower in WHITELIST:
            return True
        return False # Other 2-letter words are too risky (e.g., "at", "in", "on", "is", "pH")
        
    if length == 3:
        # 3 letters:
        # Keep: Contains digits (sd1, Pi9), All uppercase (ALS), or Whitelist
        # Filter: Common lowercase words (and, for, the - though FlashText handles boundaries, unnecessary)
        if name_lower in WHITELIST:
            return True
        if any(char.isdigit() for char in name_clean):
            return True
        if name_clean.isupper(): # e.g. ATP, DNA, keep for now
            return True
        return False # Filter out 'and', 'but' etc.
        
    # 4. Starts with special char
    if name_clean.startswith("-") or name_clean.startswith("."):
        return False
        
    return True

def get_clean_entities(entities_df):
    """Extract and Clean Entities"""
    raw_names = entities_df['name'].dropna().astype(str).unique()
    clean_names = []
    
    for name in raw_names:
        if is_valid_entity(name):
            clean_names.append(name.strip())
    
    logger.info(f"Entity Cleaning: Original {len(raw_names)} -> Cleaned {len(clean_names)}")
    return clean_names

# ================== Module 1: Keyword Matching (FlashText) ==================
def run_keyword_match(papers_df, clean_entity_names):
    logger.info(">>> Module 1: Keyword Matching (FlashText)...")
    kp = KeywordProcessor(case_sensitive=False) # Default case insensitive
    
    # FlashText automatically handles Word Boundaries
    # i.e., "gene" will not match inside "general". This is crucial!
    for name in clean_entity_names:
        kp.add_keyword(name)
            
    logger.info(f"Keyword Library Built")
    
    results = []
    # Iterate papers
    for idx, row in tqdm(papers_df.iterrows(), total=len(papers_df), desc="Keyword Matching"):
        title = str(row.get('title', ''))
        kw = str(row.get('keyword', ''))
        abst = str(row.get('abstract', ''))
        
        # Concat full text
        text = f"{title}. {kw}. {abst}"
        gid = str(row['gid'])
        
        # Extract
        found_names = kp.extract_keywords(text)
        found_names = list(set(found_names))
        
        for name in found_names:
            results.append({
                "paper_id": gid,
                "entity_name_match": name, # This stores the matched text
                "source": "keyword",
                "score": 1.0
            })
            
    logger.info(f"Keyword matching completed, found {len(results)} associations")
    return pd.DataFrame(results)

# ================== Module 2: Elasticsearch Matching ==================
def run_es_match(papers_df, clean_entity_names):
    logger.info(">>> Module 2: Elasticsearch Matching...")
    
    # Init ES (Compatible with v7 and v8)
    try:
        # For ES 8.x, timeout is deprecated in init, moved to request_timeout in operations
        es = Elasticsearch(ES_HOST, request_timeout=60)
        if not es.ping():
            logger.error(f"Cannot connect to ES at {ES_HOST}, skipping ES match.")
            return pd.DataFrame()
    except TypeError:
        # Fallback for older ES versions
        es = Elasticsearch(ES_HOST, timeout=60)
    
    # Index Check and Data Import (If needed)
    if not es.indices.exists(index=ES_INDEX):
        logger.info(f"Creating index {ES_INDEX} and importing data...")
        es.indices.create(index=ES_INDEX, body={"mappings":{"properties":{"title":{"type":"text"},"abstract":{"type":"text"}}}})
        
        actions = []
        for _, row in tqdm(papers_df.iterrows(), total=len(papers_df), desc="ES Indexing"):
            doc = {
                "_index": ES_INDEX, "_id": str(row['gid']),
                "_source": {"title": str(row.get('title', '')), "abstract": str(row.get('abstract', ''))}
            }
            actions.append(doc)
            if len(actions) >= ES_BATCH:
                try: helpers.bulk(es, actions, request_timeout=120)
                except: pass
                actions = []
        if actions: helpers.bulk(es, actions, request_timeout=120)
        es.indices.refresh(index=ES_INDEX)
    else:
        logger.info(f"Index {ES_INDEX} exists, using existing index.")
    
    # Search (Only search words above a certain length, short words are handled by keyword match, ES searching short words is noisy)
    results = []
    long_entities = [n for n in clean_entity_names if len(n) >= 4]
    
    logger.info(f"ES Search: {len(long_entities)} entities remaining after filtering short words...")
    
    for name in tqdm(long_entities, desc="ES Searching"):
        body = {
            "query": {
                "bool": {
                    "should": [
                        {"match_phrase": {"title": {"query": name, "boost": 3}}},
                        {"match_phrase": {"abstract": {"query": name, "boost": 3}}},
                        {"multi_match": {"query": name, "fields": ["title", "abstract"], "fuzziness": "AUTO"}}
                    ],
                    "minimum_should_match": 1
                }
            }
        }
        try:
            # search() signature differs slightly but body is standard
            resp = es.search(index=ES_INDEX, body=body, size=ES_SEARCH_SIZE, request_timeout=30)
            # Handle ES 8.x response object vs ES 7.x dict
            hits = resp['hits']['hits'] if isinstance(resp, dict) else resp.body['hits']['hits']
            
            for hit in hits:
                score = float(hit["_score"])
                if score < 5.0: continue 
                results.append({
                    "paper_id": hit["_id"],
                    "entity_name_match": name,
                    "source": "elasticsearch",
                    "score": score
                })
        except Exception as e:
            # pass or log debug
            pass 

    logger.info(f"ES matching completed, found {len(results)} associations")
    return pd.DataFrame(results)

# ================== Module 3: Semantic Matching (SBERT + FAISS) ==================
def run_semantic_match(papers_df, clean_entity_names):
    logger.info(">>> Module 3: Semantic Matching (SBERT + FAISS)...")
    
    try:
        model = SentenceTransformer(SBERT_MODEL_PATH)
    except:
        logger.error("Model loading failed, skipping semantic matching")
        return pd.DataFrame()

    device = "cuda" if torch_available() else "cpu"
    if device == "cuda":
        logger.info("Using GPU acceleration")
    else:
        logger.info("Using CPU inference (might be slow)")
    
    # Vectorize Papers
    logger.info("Vectorizing papers...")
    paper_texts = (papers_df['title'].astype(str) + ". " + papers_df['abstract'].astype(str)).tolist()
    paper_ids = papers_df['gid'].tolist()
    
    paper_embeddings = model.encode(paper_texts, batch_size=128, show_progress_bar=True, convert_to_numpy=True, device=device)
    
    d = paper_embeddings.shape[1]
    index = faiss.IndexFlatIP(d) 
    faiss.normalize_L2(paper_embeddings)
    index.add(paper_embeddings)
    
    # Vectorize Entities (Only long words, short words have high semantic ambiguity)
    logger.info("Vectorizing entities...")
    semantic_entities = [n for n in clean_entity_names if len(n) >= 4]
    
    entity_embeddings = model.encode(semantic_entities, batch_size=128, show_progress_bar=True, convert_to_numpy=True, device=device)
    faiss.normalize_L2(entity_embeddings)
    
    # Search
    logger.info(f"Executing FAISS search (Top {FAISS_TOPK})...")
    D, I = index.search(entity_embeddings, FAISS_TOPK)
    
    results = []
    for i, entity_name in enumerate(semantic_entities):
        distances = D[i]
        indices = I[i]
        
        for dist, idx in zip(distances, indices):
            if idx == -1: continue
            if dist < FAISS_THRESHOLD: continue 
            
            results.append({
                "paper_id": paper_ids[idx],
                "entity_name_match": entity_name,
                "source": "semantic",
                "score": float(dist)
            })
            
    logger.info(f"Semantic matching completed, found {len(results)} associations")
    return pd.DataFrame(results)

def torch_available():
    try:
        import torch
        return torch.cuda.is_available()
    except:
        return False

# ================== Main Workflow ==================
def main():
    logger.info("=== Experiment Start: Entity-Paper Multi-modal Association (V3 Balanced) ===")
    
    if not os.path.exists(PAPER_PATH) or not os.path.exists(ENTITY_PATH):
        logger.error("Input files missing.")
        return
    
    papers = robust_read_csv(PAPER_PATH)
    entities = robust_read_csv(ENTITY_PATH)
    
    if papers.empty or entities.empty:
        logger.error("Read data is empty.")
        return

    # 1. Intelligent Cleaning
    clean_names = get_clean_entities(entities)
    if not clean_names:
        logger.error("No valid entities.")
        return

    # 2. Run Matching
    df_kw = run_keyword_match(papers, clean_names)
    df_es = run_es_match(papers, clean_names)
    df_sem = run_semantic_match(papers, clean_names)
    
    # 3. Merge
    logger.info("Merging results...")
    all_res = pd.concat([df_kw, df_es, df_sem], ignore_index=True)
    
    if all_res.empty:
        logger.warning("No associations found.")
        return

    # 4. Map back to VID
    logger.info("Mapping back to VID...")
    entities_subset = entities[['name', 'vid', 'label']].drop_duplicates()
    entities_subset['name'] = entities_subset['name'].str.strip()
    
    final_df = pd.merge(
        all_res, 
        entities_subset, 
        left_on='entity_name_match', 
        right_on='name', 
        how='inner'
    )
    
    # 5. Aggregate and Deduplicate
    logger.info("Aggregating and deduplicating...")
    def agg_source(x):
        return ";".join(sorted(set(x)))
    
    final_grouped = final_df.groupby(['vid', 'paper_id', 'name', 'label']).agg({
        'score': 'max',
        'source': agg_source
    }).reset_index()
    
    # 6. Associate Paper Details
    logger.info("Associating paper details...")
    papers_lite = papers[['gid', 'title', 'abstract', 'keyword']].rename(columns={
        'gid': 'paper_id', 
        'title': 'paper_title', 
        'abstract': 'paper_abstract',
        'keyword': 'paper_keywords'
    })
    
    final_output = pd.merge(final_grouped, papers_lite, on='paper_id', how='left')
    
    # Clean newlines
    for col in ['paper_title', 'paper_abstract']:
        final_output[col] = final_output[col].astype(str).str.replace(r'[\n\r]', ' ', regex=True)
    
    # 7. Save
    csv_path = os.path.join(OUTPUT_DIR, "candidates_all_v3.csv")
    final_output.to_csv(csv_path, index=False, encoding='utf-8-sig')
    
    logger.info(f"✅ Task Completed!")
    logger.info(f"Total candidate relations: {len(final_output)}")
    logger.info(f"Results saved to: {csv_path}")

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script Name: prepare_entities_clean.py
Function: Entity Data Preparation & Extraction
Description:
    1. Reads the raw 'nodes.csv' exported from the Domain Graph (Neo4j/Nebula).
    2. Extracts entity names based on a predefined schema (TARGET_LABELS).
    3. Cleans and filters entity names (e.g., removing short strings).
    4. Outputs a standardized CSV file for the Entity Linking module.
"""

import os
import csv
import json
import logging
import pandas as pd
from tqdm import tqdm

# ================== Configuration ==================
# Dynamically determine paths based on the script's location
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)  # Assuming script is in '03_Entity_Linking'

INPUT_NODES = os.path.join(PROJECT_ROOT, "data", "neo4j_data", "nodes.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "rice_data")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

# Output file path
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "entities_for_matching.csv")

# Ensure directories exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ================== Logging Setup ==================
LOG_FILE = os.path.join(LOG_DIR, "prepare_entities.log")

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

# ================== Extraction Schema ==================
# Keys are Node Labels, Values are lists of property keys to extract as 'names'
TARGET_LABELS = {
    # --- Core Genes & Proteins ---
    "Gene_Symbol": ["Name"],
    "Gene": ["GeneID", "TranscriptName"], 
    "Protein": ["ProteinID", "Name"],
    
    # --- Phenotypes & Traits ---
    "Trait": ["Name"],
    
    # --- Gene Ontology (GO) ---
    "Biological_Process": ["Name"],
    "Molecular_Function": ["Name"],
    "Cellular_Component": ["Name"],
    
    # --- Location ---
    "Subcellular_Location": ["Name"],
    
    # --- Family & Domain ---
    "Protein_Family": ["Name"],
    "Domain": ["Name"],
    
    # --- Pathways & Enzymes ---
    "Signal_Pathway": ["Name"],
    "Metabolic_Pathway": ["Name", "KO_Identity"],
    "Enzyme": ["Ec_number"]
}

def clean_name(s):
    """
    Clean entity names:
    1. Remove whitespace.
    2. Handle NebulaGraph specific wrappers like 'Value()'.
    """
    if s is None: return ""
    s = str(s).strip()
    
    # Remove 'Value(...)' wrapper if present (specific to some Nebula exporters)
    if s.lower().startswith("value(") and s.endswith(")"):
        s = s[6:-1].replace("'", "").replace('"', "")
    return s

def main():
    log("="*60)
    log("Task Started: Entity Extraction & Preparation")
    log(f"Input File : {INPUT_NODES}")
    log(f"Output File: {OUTPUT_FILE}")
    log("="*60)
    
    extracted_data = []
    # Statistics counter for each label
    stats = {k: 0 for k in TARGET_LABELS.keys()}
    
    if not os.path.exists(INPUT_NODES):
        logger.error(f"❌ Error: Input file not found: {INPUT_NODES}")
        return

    log("Reading CSV and parsing entities...")
    
    try:
        with open(INPUT_NODES, "r", encoding="utf-8-sig") as f:
            # Estimate total lines for progress bar
            total_lines = sum(1 for _ in f) - 1
            f.seek(0)
            
            reader = csv.DictReader(f)
            
            for row in tqdm(reader, total=total_lines, desc="Processing Nodes", unit="row"):
                try:
                    nid = row["id"]
                    # Parse JSON formatted labels and properties
                    labels = json.loads(row["labels"])
                    props = json.loads(row["props"])
                    
                    for label in labels:
                        if label in TARGET_LABELS:
                            target_props = TARGET_LABELS[label]
                            
                            for prop_key in target_props:
                                val = props.get(prop_key)
                                if val:
                                    name = clean_name(val)
                                    
                                    # === Filtering ===
                                    # Ignore short names (e.g., "A", "1", "-") to reduce noise
                                    if len(name) >= 2: 
                                        extracted_data.append({
                                            "vid": nid,
                                            "name": name,
                                            "label": label
                                        })
                                        stats[label] += 1
                except Exception as e:
                    # Log debug info but continue processing
                    logging.debug(f"Row parse error: {e}")
                    continue
                    
    except Exception as e:
        logger.error(f"Fatal error reading file: {e}")
        return

    # Convert to DataFrame
    df = pd.DataFrame(extracted_data)
    
    if df.empty:
        logger.warning("⚠️ Warning: No entities extracted! Check TARGET_LABELS matches your CSV data.")
        return

    log("-" * 40)
    log(f"Raw Extracted Count: {len(df)}")
    
    # Deduplicate: Remove duplicate (vid, name) pairs
    df = df.drop_duplicates(subset=["vid", "name"])
    log(f"Unique Count (after deduplication): {len(df)}")
    
    log("-" * 40)
    log("【Extraction Statistics by Label】")
    for label, count in stats.items():
        if count > 0:
            log(f"  - {label:<25}: {count}")
    log("-" * 40)
    
    # Save Result
    try:
        df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
        log(f"✅ Entities saved successfully to: {OUTPUT_FILE}")
        
        # Preview top 5 rows
        log("Data Preview (Top 5):")
        for index, row in df.head().iterrows():
            log(f"  {row.to_dict()}")
            
    except Exception as e:
        logger.error(f"Failed to save file: {e}")

    log("Task Completed.")

if __name__ == "__main__":
    main()
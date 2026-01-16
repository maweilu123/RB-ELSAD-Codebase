#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script Name: gen_nebula_schema.py
Function: Generate Nebula Graph Schema (DDL) automatically from CSV files.
Input: nodes.csv and relationships.csv in the data directory.
Output: rice_gene_schema.ngql
Description:
    - Scans attributes from Neo4j exported CSVs.
    - Generates CREATE SPACE, TAG, and EDGE statements.
    - All properties are treated as 'string' for compatibility.
    - VID type is set to FIXED_STRING(64).
"""

import os
import csv
import json
import logging
from collections import defaultdict

# ================== Configuration ==================
# Dynamically determine paths based on the script's location
# Assuming structure: Project/01_Graph_Setup/this_script.py
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)  # Go up one level to project root

# Path definitions
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "neo4j_data")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
OUTPUT_FILE = os.path.join(DATA_DIR, "rice_gene_schema.ngql")

# Graph Space Configuration
SPACE_NAME = "rice_2_paper"
PARTITION_NUM = 10
REPLICA_FACTOR = 1
VID_TYPE = "FIXED_STRING(64)"

# Ensure log directory exists
os.makedirs(LOG_DIR, exist_ok=True)

# Logging configuration
logging.basicConfig(
    filename=os.path.join(LOG_DIR, "1_gen_schema.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ================== Scanning Functions ==================
def scan_nodes(file_path):
    """Scan node CSV to extract properties for each label."""
    label_props = defaultdict(set)
    try:
        with open(file_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    labels = json.loads(row["labels"])
                    props = json.loads(row["props"])
                    for label in labels:
                        for key in props.keys():
                            # Clean property names (replace spaces/dashes with underscores)
                            clean_key = key.replace(" ", "_").replace("-", "_")
                            label_props[label].add(clean_key)
                except Exception as e:
                    # Silently skip malformed rows to prevent crashing
                    pass
    except Exception as e:
        logging.error(f"Error reading node file: {e}")
    return label_props

def scan_relationships(file_path):
    """Scan relationship CSV to extract properties for each edge type."""
    rel_props = defaultdict(set)
    try:
        with open(file_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    rel_type = row["type"]
                    # Ensure relationship type is recorded even if props are empty
                    props = json.loads(row["props"]) if row["props"] else {}
                    for key in props.keys():
                        clean_key = key.replace(" ", "_").replace("-", "_")
                        rel_props[rel_type].add(clean_key)
                    
                    if rel_type not in rel_props:
                        rel_props[rel_type] = set()
                except Exception:
                    pass
    except Exception as e:
        logging.error(f"Error reading relationship file: {e}")
    return rel_props

# ================== Schema Generation Functions ==================
def generate_ddls(items, kind="TAG"):
    """Generate CREATE TAG or CREATE EDGE statements."""
    ddls = []
    for name, props in sorted(items.items()):
        if props:
            # Default all properties to string type for broad compatibility
            fields = ", ".join([f"`{k}` string" for k in sorted(props)])
            ddl = f"CREATE {kind} IF NOT EXISTS `{name}`({fields});"
        else:
            ddl = f"CREATE {kind} IF NOT EXISTS `{name}`();"
        ddls.append(ddl)
    return ddls

# ================== Main Execution ==================
def main():
    logging.info("=== Start generating Nebula Graph Schema ===")
    print("Initializing schema generation...")

    nodes_csv = os.path.join(DATA_DIR, "nodes.csv")
    rels_csv = os.path.join(DATA_DIR, "relationships.csv")

    # Check if source files exist
    if not os.path.exists(nodes_csv) or not os.path.exists(rels_csv):
        error_msg = f"Source CSV files not found in {DATA_DIR}. Please check the path."
        logging.error(error_msg)
        print(f"Error: {error_msg}")
        return

    # 1. Scan metadata
    print("Scanning nodes and relationships...")
    label_props = scan_nodes(nodes_csv)
    rel_props = scan_relationships(rels_csv)

    logging.info(f"Identified {len(label_props)} Tags")
    logging.info(f"Identified {len(rel_props)} Edge Types")

    # 2. Construct NGQL statements
    schema_lines = [
        f"CREATE SPACE IF NOT EXISTS {SPACE_NAME} "
        f"(partition_num={PARTITION_NUM}, replica_factor={REPLICA_FACTOR}, vid_type={VID_TYPE});",
        f"USE {SPACE_NAME};",
        ""
    ]
    
    # Add Tag definitions
    schema_lines.append("# Tag Definitions")
    schema_lines += generate_ddls(label_props, "TAG")
    schema_lines.append("")
    
    # Add Edge definitions
    schema_lines.append("# Edge Definitions")
    schema_lines += generate_ddls(rel_props, "EDGE")
    schema_lines.append("")
    
    # Add Index definitions (Optional but recommended for 'Name' property)
    schema_lines.append("# Index Definitions (Optional)")
    for label in label_props.keys():
        if "Name" in label_props[label]:
            schema_lines.append(f"CREATE TAG INDEX IF NOT EXISTS `idx_{label}_Name` ON `{label}`(`Name`(64));")

    # 3. Write to file
    try:
        with open(OUTPUT_FILE, "w", encoding="utf-8-sig") as f:
            f.write("\n".join(schema_lines))
        
        print(f"Success! Schema saved to: {OUTPUT_FILE}")
        logging.info(f"Schema generation completed successfully. Saved to {OUTPUT_FILE}")
    except Exception as e:
        print(f"Failed to write output file: {e}")
        logging.error(f"Failed to write output file: {e}")

if __name__ == "__main__":
    main()
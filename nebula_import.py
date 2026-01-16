#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script Name: nebula_import_fixed.py
Function: Final fixed version of NebulaGraph data import script.
Strategy:
    1. Phase Isolation: Separate ConnectionPools for Schema creation and Data import.
    2. Smart Waiting: Poll `DESC TAG` to ensure Schema is ready instead of blind sleep.
Description:
    - Automatically locates data files relative to the script.
    - Robust error handling and logging.
"""

import os
import csv
import json
import logging
import time
from tqdm import tqdm
from nebula3.gclient.net import ConnectionPool
from nebula3.Config import Config

# ================== Configuration ==================
# Dynamically determine paths based on the script's location
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)  # Assuming script is in a subdir like '01_Graph_Setup'

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "neo4j_data")
NGQL_FILE = os.path.join(DATA_DIR, "rice_gene_schema.ngql")
NODES_CSV = os.path.join(DATA_DIR, "nodes.csv")
RELS_CSV = os.path.join(DATA_DIR, "relationships.csv")

# Nebula Connection Config (Best practice: load from env vars)
NEBULA_HOST = os.getenv("NEBULA_HOST", "127.0.0.1")
NEBULA_PORT = int(os.getenv("NEBULA_PORT", 9669))
NEBULA_USER = os.getenv("NEBULA_USER", "root")
NEBULA_PASS = os.getenv("NEBULA_PASSWORD", "nebula") # Replace with actual password

SPACE_NAME = "rice_2_paper"
MAX_STATEMENTS_PER_BATCH = 50

# Logging
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "final_import.log")

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ================== Core Utilities ==================
def get_session_pool():
    """Create a new connection pool and session."""
    config = Config()
    config.max_connection_pool_size = 20
    pool = ConnectionPool()
    if not pool.init([(NEBULA_HOST, NEBULA_PORT)], config):
        raise Exception("Failed to connect to Nebula Graph.")
    session = pool.get_session(NEBULA_USER, NEBULA_PASS)
    return pool, session

def escape_val(v):
    """Escape special characters for nGQL."""
    if v is None: return "NULL"
    # Replace backslash with double backslash, single quote with escaped single quote
    return f"'{str(v).replace(chr(92), chr(92)+chr(92)).replace(chr(39), chr(92)+chr(39))}'"

# ================== Phase 1: Schema Creation ==================
def stage_1_create_schema():
    print("\n=== Phase 1: Create Graph Space and Schema ===")
    pool, session = get_session_pool()
    try:
        # 1. Drop existing space to ensure a clean slate
        print(f"Resetting space {SPACE_NAME}...")
        session.execute(f"DROP SPACE IF EXISTS {SPACE_NAME}")
        time.sleep(5)
        
        # 2. Read and execute NGQL
        if not os.path.exists(NGQL_FILE):
             raise FileNotFoundError(f"Schema file not found: {NGQL_FILE}")

        with open(NGQL_FILE, "r", encoding="utf-8-sig") as f:
            content = f.read()
        
        stmts = [s.strip() for s in content.split(";") if s.strip()]
        
        print(f"Executing {len(stmts)} Schema statements...")
        for stmt in stmts:
            if stmt.startswith("#"): continue
            resp = session.execute(stmt)
            if not resp.is_succeeded():
                # Ignore 'existed' errors
                if "existed" not in resp.error_msg().lower():
                    logging.error(f"Schema Execution Failed: {stmt[:50]} -> {resp.error_msg()}")
            
            # Wait longer for SPACE creation
            if "CREATE SPACE" in stmt.upper():
                time.sleep(10)
        
        print("✅ Schema statements executed successfully.")
        
    finally:
        # Crucial: Close connection completely
        session.release()
        pool.close()
        print("🔌 Phase 1 connection closed.")

# ================== Phase 2: Smart Waiting (Check) ==================
def stage_2_wait_for_schema():
    print("\n=== Phase 2: Waiting for Schema Synchronization (Smart Check) ===")
    # Mandatory physical wait
    print("⏳ Forced sleep for 30s (Allowing Storage nodes to catch up)...")
    for i in range(30):
        time.sleep(1)
        print(f"\rRemaining: {30-i}s...", end="", flush=True)
    print("\nStarting polling to check if Tag `Gene` is ready...")

    pool, session = get_session_pool()
    try:
        session.execute(f"USE {SPACE_NAME}")
        
        max_retries = 30 # Wait up to 60s
        is_ready = False
        
        for i in range(max_retries):
            # Try to describe a known Tag
            resp = session.execute("DESC TAG `Gene`;")
            if resp.is_succeeded():
                print(f"\n✅ Check Passed! Tag `Gene` is ready.")
                is_ready = True
                break
            else:
                print(f"\r❌ Not ready yet ({i+1}/{max_retries}): {resp.error_msg()}", end="", flush=True)
                time.sleep(2)
        
        if not is_ready:
            raise Exception("Timeout: Schema is still not synced. Please check Nebula cluster status.")
            
    finally:
        session.release()
        pool.close()

# ================== Phase 3: Data Import ==================
def execute_insert_batch(session, stmts):
    if not stmts: return
    for stmt in stmts:
        resp = session.execute(stmt)
        if not resp.is_succeeded():
            if "existed" not in resp.error_msg().lower():
                logging.warning(f"Insert Error: {resp.error_msg()} | {stmt[:100]}")

def stage_3_import_data():
    print("\n=== Phase 3: Start Importing Data ===")
    
    if not os.path.exists(NODES_CSV) or not os.path.exists(RELS_CSV):
        raise FileNotFoundError("Data CSV files not found.")

    pool, session = get_session_pool()
    try:
        session.execute(f"USE {SPACE_NAME}")
        
        # --- Import Nodes ---
        print("🚀 Importing Nodes...")
        with open(NODES_CSV, "r", encoding="utf-8-sig") as f:
            lines = sum(1 for _ in f) - 1
            f.seek(0)
            reader = csv.DictReader(f)
            
            batch = []
            with tqdm(total=lines, unit="row") as pbar:
                for row in reader:
                    nid = row["id"]
                    try:
                        labels = json.loads(row["labels"])
                        props = json.loads(row["props"])
                    except: 
                        pbar.update(1)
                        continue
                    
                    for label in labels:
                        if props:
                            keys = ",".join([f"`{k}`" for k in props.keys()])
                            vals = ",".join([escape_val(v) for v in props.values()])
                            stmt = f"INSERT VERTEX `{label}`({keys}) VALUES '{nid}':({vals});"
                        else:
                            stmt = f"INSERT VERTEX `{label}`() VALUES '{nid}':();"
                        batch.append(stmt)
                    
                    if len(batch) >= MAX_STATEMENTS_PER_BATCH:
                        execute_insert_batch(session, batch)
                        batch = []
                    
                    pbar.update(1)
                
                if batch: execute_insert_batch(session, batch)

        # --- Import Relationships ---
        print("\n🚀 Importing Relationships...")
        with open(RELS_CSV, "r", encoding="utf-8-sig") as f:
            lines = sum(1 for _ in f) - 1
            f.seek(0)
            reader = csv.DictReader(f)
            
            batch = []
            with tqdm(total=lines, unit="row") as pbar:
                for row in reader:
                    src, dst, rtype = row["src"], row["dst"], row["type"]
                    try: props = json.loads(row["props"])
                    except: props = {}
                    
                    if props:
                        keys = ",".join([f"`{k}`" for k in props.keys()])
                        vals = ",".join([escape_val(v) for v in props.values()])
                        stmt = f"INSERT EDGE `{rtype}`({keys}) VALUES '{src}'->'{dst}':({vals});"
                    else:
                        stmt = f"INSERT EDGE `{rtype}`() VALUES '{src}'->'{dst}':();"
                    batch.append(stmt)
                    
                    if len(batch) >= MAX_STATEMENTS_PER_BATCH:
                        execute_insert_batch(session, batch)
                        batch = []
                    
                    pbar.update(1)
                
                if batch: execute_insert_batch(session, batch)
                
    finally:
        session.release()
        pool.close()

# ================== Main Entry ==================
if __name__ == "__main__":
    try:
        # 1. Rebuild Space and Schema
        stage_1_create_schema()
        
        # 2. Smart Polling (Crucial step)
        stage_2_wait_for_schema()
        
        # 3. New Connection for Import
        stage_3_import_data()
        
        print("\n🎉 All steps completed successfully! Please verify data in Nebula Studio.")
        
    except Exception as e:
        print(f"\n❌ Fatal Error: {e}")
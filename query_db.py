"""
Query / inspect the PostgreSQL database produced by the agent.

Usage
-----
  python query_db.py list                    # list all strategies
  python query_db.py show <paper_id>         # full record for one strategy
  python query_db.py tracker                 # show the crawl tracker status
"""

import sys
import os
import json
import psycopg2
from dotenv import load_dotenv

load_dotenv()

def get_connection():
    url = os.getenv("POSTGRES_URL")
    if url:
        return psycopg2.connect(url)
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "financial_research"),
        user=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", "@Mau12345678"),
    )

def list_strategies():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT paper_id, processing_status, title FROM strategies ORDER BY crawled_at DESC;")
            rows = cur.fetchall()
            
            if not rows:
                print("No strategies found in the database.")
                return
                
            print(f"\n{'#':<4} {'Status':<10} {'Paper ID':<36}  Title")
            print("-" * 100)
            for i, row in enumerate(rows, 1):
                paper_id, status, title = row
                print(f"{i:<4} {status:<10} {paper_id}  {(title or '')[:80]}")
            print(f"\nTotal: {len(rows)} strategies")
    finally:
        conn.close()

def show_strategy(paper_id):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT strategy_data FROM strategies WHERE paper_id = %s::uuid;", (paper_id,))
            row = cur.fetchone()
            if row:
                data = row[0]
                print(json.dumps(data, indent=2, ensure_ascii=False))
            else:
                print(f"Strategy with paper_id {paper_id} not found.")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        conn.close()

def show_tracker():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT paper_id, status, title FROM crawl_tracker ORDER BY started_at DESC;")
            rows = cur.fetchall()
            
            if not rows:
                print("No tracker records found.")
                return
                
            print(f"\n{'#':<4} {'Status':<12} {'Paper ID':<36}  Title")
            print("-" * 100)
            for i, row in enumerate(rows, 1):
                paper_id, status, title = row
                print(f"{i:<4} {status:<12} {paper_id}  {(title or '')[:80]}")
    finally:
        conn.close()

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    
    if cmd == "list":
        list_strategies()
    elif cmd == "show" and len(sys.argv) > 2:
        show_strategy(sys.argv[2])
    elif cmd == "tracker":
        show_tracker()
    else:
        print(__doc__)

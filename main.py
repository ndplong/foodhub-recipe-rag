import argparse
import asyncio
import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, "dataProcessing"))
sys.path.append(os.path.join(current_dir, "rag", "src"))
from dataProcessing.mapping import preprocess
from dataProcessing.main import run_processing
from rag.main import start_culinary_session
from rag.ing import ingest_collection
from config import RECIPE_COLLECTION_NAME, RECIPES_CSV

def build_pipeline_parser():
    parser = argparse.ArgumentParser(description="Culinary AI Pipeline Orchestrator")
    
    # Pipeline Step Flags
    parser.add_argument("--preprocess", action="store_true", help="Run Step 1: Data Pre-Processing")
    parser.add_argument("--process", action="store_true", help="Run Step 2: Data Processing")
    parser.add_argument("--ingest", action="store_true", help="Run Step 3: Data Ingestion")
    parser.add_argument("--rag", action="store_true", help="Run Step 4: Interactive RAG Chat")
    parser.add_argument("--all", action="store_true", help="Run the entire pipeline sequentially")
    
    # Processing-specific Arguments
    parser.add_argument("--limit", type=int, default=30000, help="Row limit for data processing")
    parser.add_argument("--rebuild-mapping", action="store_true", help="Rebuild ingredient mappings during processing")
    
    parser.add_argument("--session-id", type=str, default="user_session_01", help="Specify a unique session ID for the RAG chat history")
    return parser

def main():
    parser = build_pipeline_parser()
    args = parser.parse_args()
    
    if not any([args.preprocess, args.process, args.ingest, args.rag, args.all]):
        parser.print_help()
        print("\nError: Please specify at least one pipeline step to run (e.g., --ingest, --rag, or --all).")
        return

    # --- STEP 1: Data Preprocessing ---
    if args.preprocess or args.all:
        print("\n" + "="*50)
        print("=== STEP 1: DATA PREPROCESSING ===")
        print("="*50)
        asyncio.run(preprocess())

    # --- STEP 2: Data Processing ---
    if args.process or args.all:
        print("\n" + "="*50)
        print("=== STEP 2: DATA PROCESSING ===")
        print("="*50)
        asyncio.run(run_processing(limit=args.limit, rebuild_mapping=args.rebuild_mapping))
        
    # --- STEP 3: Data Ingestion ---
    if args.ingest or args.all:
        print("\n" + "="*50)
        print("=== STEP 3: DATA INGESTION ===")
        print("="*50)
        
        ingest_collection(RECIPE_COLLECTION_NAME, RECIPES_CSV, doc_type="recipe")
        
    # --- STEP 4: RAG Assistant ---
    if args.rag or args.all:
        print("\n" + "="*50)
        print("=== STEP 4: RAG ASSISTANT ===")
        print("="*50)
        start_culinary_session(session_id=args.session_id)

if __name__ == "__main__":
    main()
import argparse
import asyncio
import sys
import os

# 1. Get the absolute path of the current root directory
current_dir = os.path.dirname(os.path.abspath(__file__))

# 2. Add the subdirectories to Python's path BEFORE importing
sys.path.append(os.path.join(current_dir, "dataProcessing"))
sys.path.append(os.path.join(current_dir, "rag", "src"))

# 3. Now the imports will resolve correctly
from dataProcessing.mapping import preprocess
from dataProcessing.main import run_processing
from rag.src.main import start_culinary_session
from rag.src.ing import ingest_collection
from rag.src.test import evaluate_single_turn, evaluate_multi_turn
from rag.src.evaluate import evaluate_dataset
from config import RECIPE_COLLECTION_NAME, RECIPES_CSV, OUTPUT_DIR

def build_pipeline_parser():
    parser = argparse.ArgumentParser(description="Culinary AI Pipeline Orchestrator")
    
    # Pipeline Step Flags
    parser.add_argument("--preprocess", action="store_true", help="Run Step 1: Data Pre-Processing")
    parser.add_argument("--process", action="store_true", help="Run Step 2: Data Processing")
    parser.add_argument("--ingest", action="store_true", help="Run Step 3: Data Ingestion")
    parser.add_argument("--rag", action="store_true", help="Run Step 4: Interactive RAG Chat")
    parser.add_argument("--test", action="store_true", help="Run Step 5: Run LLM tests and generate CSVs")
    parser.add_argument("--eval", action="store_true", help="Run Step 6: Evaluate test CSVs")
    parser.add_argument("--all", action="store_true", help="Run the entire pipeline sequentially")
    
    # Processing-specific Arguments
    parser.add_argument("--limit", type=int, default=30000, help="Row limit for data processing")
    parser.add_argument("--rebuild-mapping", action="store_true", help="Rebuild ingredient mappings during processing")
    
    return parser

def main():
    parser = build_pipeline_parser()
    args = parser.parse_args()
    
    # If no flags are provided, print help and exit
    if not any([args.preprocess, args.process, args.ingest, args.rag, args.test, args.eval, args.all]):
        parser.print_help()
        print("\nError: Please specify at least one pipeline step to run (e.g., --process, --test, or --all).")
        return

    # --- STEP 1: Data Preprocessing ---
    if args.preprocess or args.all:
        print("\n" + "="*50)
        print("=== STEP 1: DATA PREPROCESSING ===")
        print("="*50)
        # We use asyncio.run because run_processing is an async function
        asyncio.run(preprocess())

    # --- STEP 2: Data Processing ---
    if args.process or args.all:
        print("\n" + "="*50)
        print("=== STEP 2: DATA PROCESSING ===")
        print("="*50)
        # We use asyncio.run because run_processing is an async function
        asyncio.run(run_processing(limit=args.limit, rebuild_mapping=args.rebuild_mapping))
        
    # --- STEP 3: Data Ingestion ---
    if args.ingest or args.all:
        print("\n" + "="*50)
        print("=== STEP 3: DATA INGESTION ===")
        print("="*50)
        
        # Call your ingestion logic here once it's built
        ingest_collection(RECIPE_COLLECTION_NAME, RECIPES_CSV, doc_type="recipe")
        
    # --- STEP 4: RAG Assistant ---
    if args.rag or args.all:
        print("\n" + "="*50)
        print("=== STEP 4: RAG ASSISTANT ===")
        print("="*50)
        start_culinary_session()

    # --- STEP 5: Testing (Generate Outputs) ---
    if args.test or args.all:
        print("\n" + "="*50)
        print("=== STEP 5: GENERATING TEST DATA ===")
        print("="*50)
        evaluate_single_turn()
        evaluate_multi_turn()
        
    # --- STEP 6: Evaluation (Grade Outputs) ---
    if args.eval or args.all:
        print("\n" + "="*50)
        print("=== STEP 6: EVALUATING RESULTS ===")
        print("="*50)
        
        # Build the exact paths to where test.py saved the files
        single_path = os.path.join(OUTPUT_DIR, "results_final_single.csv")
        multi_path = os.path.join(OUTPUT_DIR, "results_final_multi.csv")
        
        evaluate_dataset(single_path, "SINGLE-TURN DATASET", is_single_turn=True)
        evaluate_dataset(multi_path, "MULTI-TURN DATASET", is_single_turn=False)


if __name__ == "__main__":
    main()
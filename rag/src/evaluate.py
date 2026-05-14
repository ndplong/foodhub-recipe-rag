import pandas as pd
import numpy as np
import re
import json
import os

from config import OUTPUT_DIR

def extract_calories(text):
    if pd.isna(text): return np.nan
    match = re.search(r'(?i)(calories|kcal|θερμίδες|calo|kalori|calorías|καロリー).*?(\d+\.?\d*)', str(text))
    return float(match.group(2)) if match else np.nan

def is_non_english(text):
    if pd.isna(text): return False
    try:
        str(text).encode('ascii')
        return False
    except UnicodeEncodeError:
        return True

def evaluate_dataset(file_path, dataset_name, is_single_turn=False):
    print(f"\n{'='*80}")
    print(f" FULL EVALUATION REPORT: {dataset_name}")
    print(f"{'='*80}")
    
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
    except FileNotFoundError:
        print(f"Error: {file_path} not found.")
        return

    total_queries = len(df)
    if total_queries == 0: return

    # ---------------------------------------------------------
    # 1. CORE METRICS & ADVANCED ERROR TRACKING
    # ---------------------------------------------------------
    # A. Extraction Error (Crashed at Intent Node)
    df['is_extraction_error'] = df['extracted_mode'].isna()
    
    # B. Generation Error (Crashed downstream, usually Token Limit hit)
    df['is_generation_error'] = df['final_response_text'].astype(str).str.contains('ERROR:', case=False, na=False)
    
    # C. Total System Errors
    df['is_system_error'] = df['is_extraction_error'] | df['is_generation_error']
    
    # D. Correctness (Must have right intent AND no system crash)
    df['is_correct'] = (df['expected_intent'] == df['extracted_mode']) & (~df['is_system_error'])
    
    extraction_err_count = df['is_extraction_error'].sum()
    generation_err_count = df['is_generation_error'].sum()
    total_error_count = df['is_system_error'].sum()
    
    correct_count = df['is_correct'].sum()
    incorrect_count = total_queries - correct_count - total_error_count

    accuracy = (correct_count / total_queries) * 100
    
    avg_latency = df['latency_sec'].mean()
    max_latency = df['latency_sec'].max()
    
    print("--- Core Performance ---")
    print(f"Total Queries Tested : {total_queries}")
    print(f"True Success Rate    : {accuracy:.2f}% ({correct_count}/{total_queries})")
    print(f"Incorrect Guesses    : {incorrect_count} queries")
    print(f"Total System Errors  : {total_error_count} queries")
    print(f"   ├─ Extraction Fails : {extraction_err_count} (Crashed reading intent)")
    print(f"   └─ Generation Fails : {generation_err_count} (Crashed generating response)")
    print(f"Average Latency      : {avg_latency:.2f} seconds")
    print(f"Max Latency          : {max_latency:.2f} seconds")

    print("\n--- Node Performance (Average Latencies) ---")
    if 'node_latencies' in df.columns:
        all_nodes = {}
        for row in df['node_latencies'].dropna():
            if pd.isna(row) or not str(row).strip(): continue
            try:
                latencies = json.loads(str(row))
                for node, time_sec in latencies.items():
                    all_nodes.setdefault(node, []).append(time_sec)
            except Exception:
                pass
        for node, times in all_nodes.items():
            print(f"  {node}: {np.mean(times):.2f}s")
            
    if 'modified_ingredients' in df.columns:
        valid_mods = df['modified_ingredients'].fillna("").astype(str)
        mods_df = df[valid_mods.str.len() > 5].copy() 
        
        if not mods_df.empty:
            print(f"\n--- Modifications Triggered ({len(mods_df)} times) ---")
            for _, row in mods_df.head(5).iterrows():
                print(f"  Query: \"{row['query']}\"")
                try:
                    ing_list = json.loads(str(row['modified_ingredients']))
                    ing_names = [f"{ing.get('name', 'Unknown')} ({ing.get('weight_grams', 0)}g)" for ing in ing_list]
                    print(f"  Resulting Recipe: {', '.join(ing_names)}\n")
                except Exception:
                    print(f"  Resulting Recipe: [Data Parsing Error]\n")
        
    # ---------------------------------------------------------
    # 2. CROSS-LINGUAL & TRANSLATION CONSISTENCY
    # ---------------------------------------------------------
    print("\n--- Cross-Lingual & Translation Analysis ---")
    df['search_has_foreign_chars'] = df['extracted_search'].apply(is_non_english)
    failed_translations = df[df['search_has_foreign_chars'] == True]

    if is_single_turn:
        df['base_query_id'] = df.index % 5 
        df['extracted_calories'] = df['final_response_text'].apply(extract_calories)

        consistency_metrics = []
        for q_id, group in df.groupby('base_query_id'):
            english_query = group.iloc[0]['query']
            unique_searches = group['extracted_search'].dropna().unique()
            cal_mean = group['extracted_calories'].mean()
            cal_std = group['extracted_calories'].std()
            
            consistency_metrics.append({
                "Base Scenario (Eng)": english_query[:35] + "...",
                "Unique Searches": len(unique_searches),
                "Failed Translations": group['search_has_foreign_chars'].sum(),
                "Avg Calories": f"{cal_mean:.1f} kcal" if pd.notna(cal_mean) else "N/A",
                "Calorie Variance": f"±{cal_std:.1f}" if pd.notna(cal_std) else "N/A"
            })
        print(pd.DataFrame(consistency_metrics).to_string(index=False))
        
    else:
        print("Checking translation stability as the conversation gets longer...\n")
        
        # 1. Extract calories just like we do for single-turn
        df['extracted_calories'] = df['final_response_text'].apply(extract_calories)
        
        # 2. Map the 100 sessions back to their 5 base scenarios (0 through 4)
        df['base_session_id'] = (df['session_id'] - 1) % 5
        
        consistency_metrics = []
        for turn_num, group in df.groupby('turn'):
            turn_total = len(group)
            intent_acc = (group['is_correct'].sum() / turn_total) * 100
            foreign_count = group['search_has_foreign_chars'].sum()
            
            # Calculate average calorie variance across all scenarios for this specific turn
            turn_variances = []
            for _, scenario_group in group.groupby('base_session_id'):
                std = scenario_group['extracted_calories'].std()
                if pd.notna(std):
                    turn_variances.append(std)
            
            avg_variance = np.mean(turn_variances) if turn_variances else np.nan
            
            consistency_metrics.append({
                "Turn Number": turn_num,
                "Total Queries": turn_total,
                "True Success Rate": f"{intent_acc:.1f}%",
                "Failed Translations": f"{foreign_count} ({(foreign_count/turn_total)*100:.1f}%)",
                "Avg Calorie Variance": f"±{avg_variance:.1f}" if pd.notna(avg_variance) else "N/A"
            })
        print(pd.DataFrame(consistency_metrics).to_string(index=False))
        
        print("\n--- Detailed Calorie Consistency by Scenario & Turn ---")
        scenario_metrics = []
        for (turn_num, base_id), group in df.groupby(['turn', 'base_session_id']):
            english_query = group.iloc[0]['query']
            cal_mean = group['extracted_calories'].mean()
            cal_std = group['extracted_calories'].std()
            
            scenario_metrics.append({
                "Turn": turn_num,
                "Base Scenario (Eng)": english_query[:35] + "...",
                "Avg Calories": f"{cal_mean:.1f} kcal" if pd.notna(cal_mean) else "N/A",
                "Calorie Variance": f"±{cal_std:.1f}" if pd.notna(cal_std) else "N/A"
            })
        print(pd.DataFrame(scenario_metrics).to_string(index=False))

    if not failed_translations.empty:
        print("\n EXAMPLES OF FAILED TRANSLATIONS (Search terms sent to DB in foreign language):")
        sample_fails = failed_translations[['lang', 'query', 'extracted_search']].drop_duplicates(subset=['extracted_search']).head(5)
        for _, row in sample_fails.iterrows():
            print(f"  [{row['lang']}] Query: \"{row['query']}\"")
            print(f"      -> Extracted DB Search: \"{row['extracted_search']}\"\n")

    # ---------------------------------------------------------
    # 3. ERROR ANALYSIS (Crashes & Misclassifications)
    # ---------------------------------------------------------
    
    # A. System Crashes Breakdown
    if total_error_count > 0:
        print("\n--- CRITICAL: SYSTEM / PIPELINE ERRORS ---")
        
        extraction_errors = df[df['is_extraction_error']]
        if not extraction_errors.empty:
            print("\n>> EXTRACTION ERRORS (Failed to parse JSON Intent):")
            for _, row in extraction_errors[['lang', 'turn' if not is_single_turn else 'lang', 'query']].iterrows():
                turn_info = f"Turn {row['turn']} | " if not is_single_turn else ""
                print(f"  [{row['lang']}] {turn_info}Query: \"{row['query']}\"")
                
        generation_errors = df[df['is_generation_error']]
        if not generation_errors.empty:
            print("\n>> GENERATION ERRORS (Intent was correct, but Response Generator crashed):")
            for _, row in generation_errors[['lang', 'turn' if not is_single_turn else 'lang', 'query', 'expected_intent']].iterrows():
                turn_info = f"Turn {row['turn']} | " if not is_single_turn else ""
                print(f"  [{row['lang']}] {turn_info}Query: \"{row['query']}\" (Intent: {row['expected_intent']})")

    # B. Intent Misclassifications
    failed_intents = df[(~df['is_correct']) & (~df['is_system_error'])]
    if not failed_intents.empty:
        print("\n--- Intent Confusion Matrix (Wrong Guesses) ---")
        confusion = failed_intents.groupby(['expected_intent', 'extracted_mode']).size().reset_index(name='count')
        for _, row in confusion.iterrows():
            print(f"Expected: '{row['expected_intent']}'  -->  Agent Guessed: '{row['extracted_mode']}' ({row['count']} times)")
            
        print("\n--- Sample Intent Failures ---")
        sample_errors = failed_intents[['lang', 'turn' if not is_single_turn else 'lang', 'query', 'expected_intent', 'extracted_mode']].head(3)
        for _, row in sample_errors.iterrows():
            turn_info = f"Turn {row['turn']} | " if not is_single_turn else ""
            print(f"[{row['lang']}] {turn_info}Query: \"{row['query']}\"")
            print(f"  Expected: {row['expected_intent']} | Got: {row['extracted_mode']}\n")

if __name__ == "__main__":
    SINGLE_RESULTS_PATH = os.path.join(OUTPUT_DIR, "results_final_single.csv")
    MULTI_RESULTS_PATH = os.path.join(OUTPUT_DIR, "results_final_multi.csv")
    
    evaluate_dataset(SINGLE_RESULTS_PATH, "SINGLE-TURN DATASET", is_single_turn=True)
    evaluate_dataset(MULTI_RESULTS_PATH, "MULTI-TURN DATASET", is_single_turn=False)
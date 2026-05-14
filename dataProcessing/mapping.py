import pandas as pd
import numpy as np
import asyncio
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from tqdm.asyncio import tqdm_asyncio

from config import (
    INGREDIENT_DIR,
    INGREDIENTS_CSV,
    SMALL_LLM_MODEL_NAME,
    MAX_CONCURRENT
)

INGREDIENT_DATA = INGREDIENT_DIR
FOOD_PATH = INGREDIENT_DATA / "food.csv"
FOOD_NUTRIENT_PATH = INGREDIENT_DATA / "food_nutrient.csv"
NUTRIENT_PATH = INGREDIENT_DATA / "nutrient.csv"

# ==========================================
# 1. LLM SCHEMAS & ASYNC FUNCTIONS
# ==========================================
class NaturalNameResponse(BaseModel):
    natural_name: str = Field(description="The clean, conversational name of the ingredient.")

async def rewrite_name(client: AsyncOpenAI, sem: asyncio.Semaphore, ingredient_id: int, original_name: str) -> dict:
    prompt = f"""
    Convert the following USDA database food description into a natural, conversational recipe ingredient name. 
    Keep important states (cooked, raw, dried, canned) but remove irrelevant agricultural metadata (e.g., "year round average", "solids and liquids", "NFS").
    Make it sound like an ingredient you would see in a standard recipe book.

    USDA Name: "Tomatoes, red, ripe, raw, year round average"
    Natural Name: "raw red tomatoes"

    USDA Name: "Pork, fresh, loin, tenderloin, cooked, roasted"
    Natural Name: "roasted pork tenderloin"

    USDA Name: "Beans, snap, green, canned, regular pack, drained solids"
    Natural Name: "canned green beans"

    USDA Name: "{original_name}"
    Natural Name:
    """

    async with sem:
        try:
            res = await client.chat.completions.parse(
                model=SMALL_LLM_MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are a precise culinary data normalization tool. Return only the requested JSON."},
                    {"role": "user", "content": prompt},
                ],
                response_format=NaturalNameResponse,
                temperature=0.0,
                max_tokens=50,
            )
            natural_name = res.choices[0].message.parsed.natural_name
            return {"ID": ingredient_id, "Natural Name": natural_name.lower().strip()}
        
        except Exception as e:
            # Fallback to a heavily cleaned version of the original name if LLM fails
            fallback = str(original_name).split(',')[0].lower().strip()
            return {"ID": ingredient_id, "Natural Name": fallback}

async def generate_natural_names(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\nGenerating natural names for {len(df)} ingredients using {SMALL_LLM_MODEL_NAME}...")
    
    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="none")
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    
    tasks = [
        rewrite_name(client, semaphore, row["ID"], row["Name"]) 
        for _, row in df.iterrows()
    ]
    
    results = await tqdm_asyncio.gather(*tasks, desc="Rewriting Names")
    
    # Map results back to the dataframe
    result_dict = {item["ID"]: item["Natural Name"] for item in results}
    df["Natural Name"] = df["ID"].map(result_dict)
    
    return df

# ==========================================
# 2. MAIN DATA PIPELINE
# ==========================================
def process_usda_data():
    print("Loading USDA Datasets...")
    df_food = pd.read_csv(FOOD_PATH)
    df_food_nutrient = pd.read_csv(FOOD_NUTRIENT_PATH)
    df_nutrient = pd.read_csv(NUTRIENT_PATH)

    nutrient_mapping = {
        'Carbohydrate, by difference': 'Carbohydrates (g)',
        'Carbohydrate, by summation': 'Carbohydrates (g)',
        'Protein': 'Protein (g)',
        'Total lipid (fat)': 'Fat (g)',
        'Fiber, total dietary': 'Dietary Fiber (g)',
        'Calcium, Ca': 'Calcium (mg)',
        'Iron, Fe': 'Iron (mg)',
        'Magnesium, Mg': 'Magnesium (mg)',
        'Phosphorus, P': 'Phosphorus (mg)',
        'Potassium, K': 'Potassium (mg)',
        'Sodium, Na': 'Sodium (mg)',
        'Zinc, Zn': 'Zinc (mg)',
        'Copper, Cu': 'Copper (mg)',
        'Manganese, Mn': 'Manganese (mg)',
        'Selenium, Se': 'Selenium (mcg)',
        'Vitamin C, total ascorbic acid': 'Vitamin C (mg)',
        'Thiamin': 'Vitamin B1 (mg)',
        'Riboflavin': 'Vitamin B2 (mg)',
        'Niacin': 'Vitamin B3 (mg)',
        'Pantothenic acid': 'Vitamin B5 (mg)',
        'Vitamin B-6': 'Vitamin B6 (mg)',
        'Folate, total': 'Vitamin B11 (mcg)',
        'Vitamin B-12': 'Vitamin B12 (mcg)',
        'Vitamin A, RAE': 'Vitamin A (mcg)',
        'Vitamin A, IU': 'Vitamin A (IU)',
        'Vitamin E (alpha-tocopherol)': 'Vitamin E (mg)',
        'Vitamin D (D2 + D3)': 'Vitamin D (mcg)',
        'Vitamin K (phylloquinone)': 'Vitamin K (mcg)',
        'Cholesterol': 'Cholesterol (mg)',
        'Fatty acids, total saturated': 'Saturated Fats (g)',
        'Fatty acids, total monounsaturated': 'Monounsaturated Fats (g)',
        'Fatty acids, total polyunsaturated': 'Polyunsaturated Fats (g)',
        'Water': 'Water (g)'
    }

    def assign_target_name(row):
        name = str(row['name'])
        unit = str(row['unit_name']).upper()
        if 'Energy' in name:
            if unit == 'KCAL':
                return 'Energy_KCAL'
            elif unit == 'KJ':
                return 'Energy_kJ'
            return None
        return nutrient_mapping.get(name)

    print("Mapping nutrients and pivoting tables...")
    df_nutrient['target_name'] = df_nutrient.apply(assign_target_name, axis=1)
    df_nutrient_filtered = df_nutrient.dropna(subset=['target_name']).copy()

    df_merged = df_food_nutrient.merge(
        df_nutrient_filtered[['id', 'target_name']], 
        left_on='nutrient_id', 
        right_on='id', 
        how='inner'
    )

    df_pivot = df_merged.pivot_table(
        index='fdc_id', 
        columns='target_name', 
        values='amount', 
        aggfunc='max' 
    ).reset_index()

    if 'Energy_KCAL' not in df_pivot.columns:
        df_pivot['Energy_KCAL'] = np.nan
    if 'Energy_kJ' not in df_pivot.columns:
        df_pivot['Energy_kJ'] = np.nan

    df_pivot['Calories (kcal)'] = df_pivot['Energy_KCAL'].fillna(df_pivot['Energy_kJ'] / 4.184)
    df_final = df_food[['fdc_id', 'description']].merge(df_pivot, on='fdc_id', how='inner')

    df_final.rename(columns={
        'fdc_id': 'ID',
        'description': 'Name'
    }, inplace=True)

    ordered_cols = [
        'ID', 'Name', 'Calories (kcal)', 'Carbohydrates (g)', 'Protein (g)', 'Fat (g)', 
        'Dietary Fiber (g)', 'Saturated Fats (g)', 'Monounsaturated Fats (g)', 
        'Polyunsaturated Fats (g)', 'Cholesterol (mg)', 'Sodium (mg)', 'Calcium (mg)', 
        'Copper (mg)', 'Iron (mg)', 'Magnesium (mg)', 'Manganese (mg)', 'Phosphorus (mg)', 
        'Potassium (mg)', 'Selenium (mcg)', 'Zinc (mg)', 'Vitamin A (mcg)', 
        'Vitamin B1 (mg)', 'Vitamin B2 (mg)', 'Vitamin B3 (mg)', 'Vitamin B5 (mg)', 
        'Vitamin B6 (mg)', 'Vitamin B11 (mcg)', 'Vitamin B12 (mcg)', 'Vitamin C (mg)', 
        'Vitamin D (mcg)', 'Vitamin E (mg)', 'Vitamin K (mcg)', 'Water (g)'
    ]

    for col in ordered_cols:
        if col not in df_final.columns:
            df_final[col] = 0.0

    df_final = df_final[ordered_cols]
    df_final.fillna(0.0, inplace=True)
    
    return df_final

async def preprocess():
    # 1. Run the synchronous pandas logic
    df_final = process_usda_data()
    
    # 2. Run the asynchronous LLM generation
    df_augmented = await generate_natural_names(df_final)
    
    # Reorder columns to put natural_name right after Name
    cols = df_augmented.columns.tolist()
    cols.insert(2, cols.pop(cols.index('Natural Name')))
    df_augmented = df_augmented[cols]
    
    # 3. Save the results
    df_augmented.to_csv(INGREDIENTS_CSV, index=False)
    print(f"\nData mapping and LLM augmentation complete! File saved to: {INGREDIENTS_CSV}")
import asyncio
import os
import numpy as np
import pandas as pd
import ast
from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient
from qdrant_client import models
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio
from utils import calculate_dietary_tags

from nlp_utils import (
    DEFAULT_PROPS,
    SAVE_INTERVAL,
    CATEGORY_DEFAULTS,
    BANNED_ITEMS,
    get_category_bypass,
    get_async_client,
    get_reranker,
    semaphore,
)
from config import (
    INGREDIENT_COLLECTION_NAME,
    ID_MAP_FILE,
    LLM_MODEL_NAME,
    PORTION_DATA_CSV,
    PORTION_CACHE_FILE,
    QDRANT_URL,
    REGISTRY_FILE,
    INGREDIENT_EMBEDDING_MODEL_NAME,
)
from schema import IngredientDensity
from utils import load_json, save_json
from parsing import ParsedIngredient, inject_state_to_query

_embedding_model = None
_embedding_lock = asyncio.Lock()

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        print("Loading BGEM3FlagModel...")
        _embedding_model = BGEM3FlagModel(INGREDIENT_EMBEDDING_MODEL_NAME, use_fp16=True, device="cuda")
    return _embedding_model

def init_qdrant(ing_df):
    model = get_embedding_model() 
    q_client = QdrantClient(url=QDRANT_URL)

    if not q_client.collection_exists(INGREDIENT_COLLECTION_NAME):
        print("Building Qdrant collection...")

        q_client.create_collection(
            collection_name=INGREDIENT_COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(
                    size=1024,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
            hnsw_config=models.HnswConfigDiff(
                m=32,
                ef_construct=300,
            ),
        )

        docs = ing_df["Natural Name"].astype(str).tolist()
        metas = []
        for _, row in ing_df.iterrows():
            ing_name = str(row.get("Natural Name", row["Name"]))
            
            # --- 1. GRAB TAGS FROM CSV INSTEAD OF CALCULATING ---
            tags_str = str(row.get("dietary_tags", "[]"))
            try:
                # Convert the string representation "['Vegan']" into a real Python list ['Vegan']
                diet_tags = ast.literal_eval(tags_str) 
            except (ValueError, SyntaxError):
                diet_tags = []
            # ----------------------------------------------------
            
            metas.append({
                "ID": int(row["ID"]), 
                "Name": str(row["Name"]),
                "Natural Name": ing_name,
                "dietary_tags": diet_tags
            })

        batch_size = 256

        for i in tqdm(range(0, len(docs), batch_size), desc="Embedding and uploading ingredients"):
            batch_docs = docs[i:i + batch_size]
            batch_metas = metas[i:i + batch_size]
            embeddings = model.encode(batch_docs, return_dense=True, return_sparse=True, return_colbert_vecs=False)
            dense_vecs = embeddings["dense_vecs"]
            lexical_weights = embeddings["lexical_weights"]

            points = []
            for j, doc in enumerate(batch_docs):
                sparse_indices = [int(k) for k in lexical_weights[j].keys()]
                sparse_values = [float(v) for v in lexical_weights[j].values()]

                points.append(models.PointStruct(
                    id=int(batch_metas[j]["ID"]),
                    payload=batch_metas[j],
                    vector={
                        "dense": dense_vecs[j].tolist(),
                        "sparse": models.SparseVector(
                            indices=sparse_indices,
                            values=sparse_values,
                        ),
                    }
                ))

            q_client.upsert(
                collection_name=INGREDIENT_COLLECTION_NAME,
                points=points,
            )

        # --- 2. CREATE THE PAYLOAD INDEX FOR FAST SEARCHING ---
        print("Creating payload index for dietary_tags...")
        q_client.create_payload_index(
            collection_name=INGREDIENT_COLLECTION_NAME,
            field_name="dietary_tags",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        # ------------------------------------------------------

    return q_client


def load_or_build_portion_dict():
    if os.path.exists(PORTION_CACHE_FILE):
        return load_json(PORTION_CACHE_FILE)

    print("Building USDA portion lookup dictionary...")
    portion_df = pd.read_csv(PORTION_DATA_CSV)
    portion_dict = {}

    for fdc_id, group in portion_df.groupby("fdc_id"):
        usda_lines = []
        for _, row in group.iterrows():
            mod = f" (Modifier: {row['modifier']})" if pd.notna(row["modifier"]) else ""
            desc = row["portion_description"] if pd.notna(row.get("portion_description")) else "unit"
            usda_lines.append(f"{row['amount']} {desc}{mod} = {row['gram_weight']}g")
        portion_dict[str(fdc_id)] = "\n".join(usda_lines)

    save_json(PORTION_CACHE_FILE, portion_dict)
    return portion_dict

async def fetch_ner_mapping(ner, raw, q_client):
    async with semaphore:
        parsed_raw = ParsedIngredient(raw)
        smart_query = inject_state_to_query(ner, parsed_raw)

        # 1. Grab the embedding model
        model = get_embedding_model()

        # 2. Embed the query text explicitly for BOTH dense and sparse
        async with _embedding_lock:
            encoded_query = await asyncio.to_thread(
                lambda: model.encode([smart_query], return_dense=True, return_sparse=True, return_colbert_vecs=False)
            )
        
        dense_query = encoded_query['dense_vecs'][0].tolist()
        sparse_weights = encoded_query['lexical_weights'][0]
        
        sparse_query = models.SparseVector(
            indices=[int(idx) for idx in sparse_weights.keys()],
            values=[float(val) for val in sparse_weights.values()]
        )

        # 3. Perform Hybrid Search using Reciprocal Rank Fusion (RRF)
        results = await asyncio.to_thread(
            q_client.query_points,
            collection_name=INGREDIENT_COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using="dense",
                    limit=10,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using="sparse",
                    limit=10,
                )
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=10, 
        )

        # Note: query_points returns an object where the hits are inside `.points`
        if not results.points:
            return ner, 0

        # 4. Extract just the database names from the hybrid results
        documents = [hit.payload.get("Name", "") if hit.payload else "" for hit in results.points]

        # 5. Grab the initialized reranker from config
        reranker = get_reranker()

        # 6. FastEmbed's TextCrossEncoder returns an iterable of float scores
        scores = await asyncio.to_thread(
            lambda: list(reranker.rerank(smart_query, documents))
        )

        # 7. Find the index of the highest score and return the ID
        best_idx = int(np.argmax(scores))
        best_match = results.points[best_idx]

        return ner, int(best_match.id)

async def fetch_properties(ner, name, raw_text, usda_portions_text):
    bypass_category = get_category_bypass(ner)
    if bypass_category and bypass_category in CATEGORY_DEFAULTS:
        return str(ner), {
            "category": bypass_category,
            **CATEGORY_DEFAULTS[bypass_category],
        }
    async with semaphore:
        async_client = get_async_client()
        try:
            raw_text = " ".join(str(raw_text).split()[:15]) + "..."
            ner = " ".join(str(ner).split()[:10])

            prompt = f"""
            You are an expert culinary data scientist calculating standard baseline ingredient weights.

            Target Ingredient (USE THIS FOR PHYSICAL CATEGORY & SHAPE): "{ner}"
            Nutritional Database Proxy (For context only): "{name}"
            Recipe Context: "{raw_text}"

            USDA Ground Truth Portions (USE THESE AS YOUR ANCHOR):
            {"\n".join(str(usda_portions_text).split("\n")[:4]) if usda_portions_text else "No USDA data available."}

            CRITICAL RULES:
            1. Categorize Physical Form strictly based on the "Target Ingredient".
               (e.g., If Target is "rice paper" but Proxy is "wild rice", categorize as "wrapper").
            2. Anchor to USDA Data if relevant.
            3. Use Category Defaults for missing values.
            4. Provide realistic estimates for all requested fields based on the Target Ingredient.

            Output only valid JSON matching the requested schema.
            """

            res = await async_client.chat.completions.parse(
                model=LLM_MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are a precise culinary data API. No conversation, no markdown code blocks, no explanations."},
                    {"role": "user", "content": prompt},
                ],
                response_format=IngredientDensity,
                temperature=0.0,
                max_tokens=250,
            )

            p = res.choices[0].message.parsed

            base = CATEGORY_DEFAULTS.get(p.assigned_category, DEFAULT_PROPS)

            return str(ner), {
                "category": p.assigned_category,
                "cup": min(p.grams_per_cup, base["cup"] * 1.5),
                "piece": min(p.grams_per_piece, base["piece"] * 2.0),
                "container": min(p.grams_per_container, base["container"] * 1.5),
                "can": min(p.grams_per_can, base["can"] * 1.5),
                "bottle": min(p.grams_per_bottle, base["bottle"] * 1.5),
                "package": min(p.grams_per_package, base["package"] * 1.5),
                "box": min(p.grams_per_box, base["box"] * 1.5),
                "unquantified": min(p.unquantified_default_grams, base["unquantified"] * 2.0),
            }
        except Exception as e:
            print(f"\n[LLM Error on '{ner}']: {e}") # Print the error!
            return str(ner), DEFAULT_PROPS
# Category Fallback Defaults:
#             {__import__("json").dumps(__import__("config").CATEGORY_DEFAULTS, indent=2)}


def _collect_missing_ners(all_ner_pairs, id_map):
    missing_ners = {}

    for ner, raw in all_ner_pairs:
        key = str(ner).lower().strip()

        if not key or key in BANNED_ITEMS:
            continue

        if key not in id_map:
            has_num = any(c.isdigit() for c in str(raw))
            prev = missing_ners.get(key)
            if not prev or (has_num and not prev["has_num"]):
                missing_ners[key] = {"raw": str(raw), "has_num": has_num}

    return missing_ners


def _collect_missing_props(all_ner_pairs, registry, id_map, name_to_id):
    missing_props = {}

    for ner, raw in all_ner_pairs:
        key = str(ner).lower().strip()

        if not key or key in BANNED_ITEMS:
            continue

        if key in registry:
            continue

        has_num = any(c.isdigit() for c in str(raw))
        prev = missing_props.get(key)
        if not prev or (has_num and not prev["has_num"]):
            i = id_map.get(key) or name_to_id.get(key, 0)
            missing_props[key] = {"raw": str(raw), "has_num": has_num, "id": i}

    return missing_props

PROPERTY_BATCH_SIZE = 100
async def ensure_mappings(all_ner_pairs, ing_df, rebuild=False):
    id_to_name = dict(zip(ing_df.ID, ing_df.Name))
    name_to_id = {str(v).lower(): int(k) for k, v in id_to_name.items()}

    if rebuild:
        id_map = {}
        registry = {}
    else:
        id_map = load_json(ID_MAP_FILE)
        registry = load_json(REGISTRY_FILE)

    portion_dict = {}

    missing_ners = _collect_missing_ners(all_ner_pairs, id_map)
    missing_props = _collect_missing_props(all_ner_pairs, registry, id_map, name_to_id)

    if not rebuild and not missing_ners and not missing_props:
        return id_map, registry, portion_dict

    q_client = None
    if missing_ners:
        q_client = init_qdrant(ing_df)

    if missing_ners:
        print(f"\nFound {len(missing_ners)} missing NER maps.")

        get_reranker()

        ner_tasks = [fetch_ner_mapping(ner, data["raw"], q_client) for ner, data in missing_ners.items()]

        for count, task in enumerate(tqdm_asyncio.as_completed(ner_tasks, desc="NER Mapping")):
            ner, mid = await task
            id_map[ner] = mid
            if count > 0 and count % SAVE_INTERVAL == 0:
                save_json(ID_MAP_FILE, id_map)

        save_json(ID_MAP_FILE, id_map)

    missing_props = _collect_missing_props(all_ner_pairs, registry, id_map, name_to_id)

    if missing_props:
        print(f"\nFound {len(missing_props)} missing density properties.")
        portion_dict = load_or_build_portion_dict()
        prop_items = list(missing_props.items())

        for start in range(0, len(prop_items), PROPERTY_BATCH_SIZE):
            batch = prop_items[start:start + PROPERTY_BATCH_SIZE]
            prop_tasks = []

            for ner, data in batch:
                i = data["id"]
                name = id_to_name.get(i, "unknown") if i else "unknown"
                usda_portions_text = portion_dict.get(str(i), "") if i else ""
                prop_tasks.append(fetch_properties(ner, name, data["raw"], usda_portions_text))

            for task in tqdm_asyncio.as_completed(
                prop_tasks,
                desc=f"Density Properties {start // PROPERTY_BATCH_SIZE + 1}",
                total=len(prop_tasks),
            ):
                ner_key, props = await task
                registry[ner_key] = props

            save_json(REGISTRY_FILE, registry)

    return id_map, registry
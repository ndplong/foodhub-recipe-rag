"""ingredients.csv aisle must stay a string on the Qdrant payload."""

from __future__ import annotations

from rag.aisle import aisle_for_mapped_id
from rag.ing import load_ingredient_documents


def test_load_ingredient_documents_keeps_aisle_string(tmp_path):
    csv_path = tmp_path / "ingredients.csv"
    csv_path.write_text(
        "ID,Name,Natural Name,dietary_tags,aisle,Calories (kcal)\n"
        "167512,Biscuits,biscuit dough,[],Baked Products,307.0\n",
        encoding="utf-8",
    )
    docs = load_ingredient_documents(str(csv_path))
    assert len(docs) == 1
    assert docs[0].metadata["ID"] == 167512
    assert docs[0].metadata["aisle"] == "Baked Products"
    assert docs[0].metadata["Calories (kcal)"] == 307.0


def test_load_ingredient_documents_fills_missing_aisle(tmp_path):
    csv_path = tmp_path / "ingredients.csv"
    csv_path.write_text(
        "ID,Name,Natural Name,dietary_tags,Calories (kcal)\n"
        "167512,Biscuits,biscuit dough,[],307.0\n",
        encoding="utf-8",
    )
    docs = load_ingredient_documents(str(csv_path))
    assert docs[0].metadata["aisle"] == aisle_for_mapped_id(167512)

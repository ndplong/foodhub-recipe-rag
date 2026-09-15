"""Catalog recipe translations: CSV parse + overlay (no Qdrant required)."""

from __future__ import annotations

import csv
from pathlib import Path

from rag.ing import load_recipe_translation_documents
from rag.recipe_translation import overlay_translation


def test_overlay_uses_catalog_when_present():
    title, ings, dirs = overlay_translation(
        "Chili",
        ["1 onion"],
        ["Cook."],
        {
            "title": "Ớt hầm",
            "ingredients": ["1 củ hành tây"],
            "directions": ["Nấu."],
        },
    )
    assert title == "Ớt hầm"
    assert ings == ["1 củ hành tây"]
    assert dirs == ["Nấu."]


def test_overlay_keeps_english_when_missing():
    title, ings, dirs = overlay_translation("Chili", ["1 onion"], ["Cook."], None)
    assert title == "Chili"
    assert ings == ["1 onion"]
    assert dirs == ["Cook."]


def test_load_translation_csv(tmp_path: Path):
    path = tmp_path / "recipe_translations.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["id", "locale", "title", "ingredients", "directions"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "id": "1",
                "locale": "vi",
                "title": "Ớt Hầm",
                "ingredients": '["2 muỗng canh dầu olive", "1 nhánh hành tây"]',
                "directions": '["Đun dầu.", "Thêm hành tây."]',
            }
        )

    docs = load_recipe_translation_documents(str(path))
    assert len(docs) == 1
    meta = docs[0].metadata
    assert meta["RecipeId"] == 1
    assert meta["locale"] == "vi"
    assert meta["RecipeName"] == "Ớt Hầm"
    assert meta["ingredients"] == ["2 muỗng canh dầu olive", "1 nhánh hành tây"]
    assert meta["directions"] == ["Đun dầu.", "Thêm hành tây."]

"""Apply human review decisions and optionally re-ingest Qdrant on GPU."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from config import (
    DATA_ROOT,
    RECIPES_CSV,
    REPO_ROOT,
)
from data_preprocess.config import (
    FINAL_RECIPES_CSV,
    RECIPES_BACKUP_CSV,
    REVIEW_CSV,
)
from data_preprocess.csv_utils import load_recipes_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply human review decisions to recipes.csv."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=RECIPES_CSV,
        help="Original recipes CSV",
    )
    parser.add_argument(
        "--review",
        type=Path,
        default=REVIEW_CSV,
        help="Human-reviewed CSV from filter_recipes",
    )
    parser.add_argument(
        "--final-output",
        type=Path,
        default=FINAL_RECIPES_CSV,
        help="Path for filtered final recipes CSV",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print summary only; do not write files or ingest",
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Re-ingest Qdrant after writing final recipes",
    )
    parser.add_argument(
        "--skip-replace",
        action="store_true",
        help="Write final_recipes.csv but do not replace recipes.csv",
    )
    return parser


def load_ids_to_remove(review_path: Path) -> tuple[set[int], set[int], int]:
    if not review_path.exists():
        raise FileNotFoundError(
            f"Review file not found: {review_path}. Run filter_recipes first."
        )

    review_df = pd.read_csv(review_path).fillna("")
    flagged_ids = set(int(x) for x in review_df["id"])
    keep_ids = set()
    remove_ids = set()

    for _, row in review_df.iterrows():
        recipe_id = int(row["id"])
        decision = str(row.get("decision", "remove")).strip().lower()
        if decision == "keep":
            keep_ids.add(recipe_id)
        else:
            remove_ids.add(recipe_id)

    return remove_ids, keep_ids, len(flagged_ids)


def apply_filter(source_df: pd.DataFrame, remove_ids: set[int]) -> pd.DataFrame:
    return source_df[~source_df["id"].isin(remove_ids)].copy()


def is_running_in_docker() -> bool:
    return Path("/.dockerenv").exists()


def warn_gpu_contention() -> None:
    print(
        "\nWARNING: GPU ingest uses VRAM. Stop text_rag/vLLM or avoid heavy GPU "
        "workloads during ingest on 8GB cards.\n"
    )


def run_ingest_host() -> None:
    warn_gpu_contention()
    compose_file = REPO_ROOT / "docker-compose.yml"
    subprocess.run(
        ["docker", "compose", "-f", str(compose_file), "up", "-d", "qdrant"],
        check=True,
        cwd=REPO_ROOT,
    )
    subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            str(compose_file),
            "--profile",
            "tools-gpu",
            "run",
            "--rm",
            "ingest-gpu",
        ],
        check=True,
        cwd=REPO_ROOT,
    )


def run_ingest_inprocess(csv_path: Path) -> None:
    import os

    warn_gpu_contention()
    os.environ["RECIPES_CSV"] = str(csv_path)
    from config import RECIPE_COLLECTION_NAME
    from rag.ing import ingest_collection, ingest_ingredients_from_recipes

    ingest_collection(RECIPE_COLLECTION_NAME, csv_path, doc_type="recipe")
    ingest_ingredients_from_recipes(csv_path)


def run_ingest(csv_path: Path) -> None:
    if is_running_in_docker():
        run_ingest_inprocess(csv_path)
    else:
        run_ingest_host()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    source_df = load_recipes_csv(args.source)
    remove_ids, keep_ids, flagged_count = load_ids_to_remove(args.review)
    final_df = apply_filter(source_df, remove_ids)

    total = len(source_df)
    removed = len(remove_ids)
    kept_from_review = len(keep_ids)
    final_count = len(final_df)

    print("=== Apply Review Summary ===")
    print(f"Source recipes:        {total}")
    print(f"Flagged for review:    {flagged_count}")
    print(f"Marked keep:           {kept_from_review}")
    print(f"Marked remove/default: {removed}")
    print(f"Final recipes:         {final_count}")

    if args.dry_run:
        print("\nDry run — no files written.")
        return

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    args.final_output.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(args.final_output, index=False)
    print(f"\nWrote {final_count} recipes to {args.final_output}")

    if not args.skip_replace:
        if args.source.exists():
            shutil.copy2(args.source, RECIPES_BACKUP_CSV)
            print(f"Backed up {args.source} -> {RECIPES_BACKUP_CSV}")
        shutil.copy2(args.final_output, args.source)
        print(f"Replaced {args.source} with final recipes")

    if args.ingest:
        ingest_path = args.source if not args.skip_replace else args.final_output
        print(f"\nStarting Qdrant ingest from {ingest_path} ...")
        run_ingest(ingest_path)
        print("Ingest complete.")


if __name__ == "__main__":
    main()

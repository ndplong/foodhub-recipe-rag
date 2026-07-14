"""Scan recipes.csv with vLLM and write flagged recipes for human review."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from config import RECIPES_CSV
from data_preprocess.config import (
    CHECKPOINT_FILE,
    FIELD_TRUNCATE_CHARS,
    LLM_CONCURRENCY,
    REVIEW_CSV,
)
from data_preprocess.csv_utils import load_recipes_csv
from data_preprocess.llm_client import build_review_chain, wait_for_vllm
from data_preprocess.review_core import (
    append_checkpoint,
    collect_flagged_rows,
    load_checkpoint,
    pending_recipe_rows,
    process_pending_in_waves,
    write_review_csv,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Flag suspicious recipes in recipes.csv using vLLM."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=RECIPES_CSV,
        help="Source recipes CSV (default: data/recipes.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REVIEW_CSV,
        help="Output review CSV path",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_FILE,
        help="Checkpoint JSONL path for resume",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N unprocessed recipes (for testing)",
    )
    parser.add_argument(
        "--start-id",
        type=int,
        default=None,
        help="Skip recipes with id less than this value",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint file",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Skip waiting for vLLM to become ready",
    )
    return parser


async def process_recipes(
    df,
    checkpoint_path: Path,
    processed: dict[int, dict],
    limit: int | None,
) -> None:
    chain = build_review_chain()
    pending = pending_recipe_rows(df, processed, limit)

    def on_entry(row, entry: dict) -> None:
        recipe_id = int(entry["id"])
        append_checkpoint(checkpoint_path, entry)
        processed[recipe_id] = entry

    await process_pending_in_waves(
        chain,
        pending,
        FIELD_TRUNCATE_CHARS,
        wave_size=LLM_CONCURRENCY,
        on_entry=on_entry,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.no_wait:
        wait_for_vllm()

    df = load_recipes_csv(args.input)
    if args.start_id is not None:
        df = df[df["id"] >= args.start_id]

    processed = load_checkpoint(args.checkpoint) if args.resume else {}
    if not args.resume and args.checkpoint.exists():
        args.checkpoint.unlink()

    asyncio.run(process_recipes(df, args.checkpoint, processed, args.limit))
    all_flagged = collect_flagged_rows(processed)
    write_review_csv(all_flagged, args.output)

    total_processed = len(processed)
    total_flagged = sum(1 for e in processed.values() if e.get("needs_review"))
    print(
        f"Done. Processed {total_processed} recipes, "
        f"flagged {total_flagged} for human review."
    )


if __name__ == "__main__":
    main()

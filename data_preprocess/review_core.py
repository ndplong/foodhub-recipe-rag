"""Shared recipe review logic for local vLLM and Modal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from data_preprocess.csv_utils import format_list_for_llm, review_row_to_dict
from data_preprocess.schemas import RecipeQualityReview


def load_checkpoint(path: Path) -> dict[int, dict]:
    processed: dict[int, dict] = {}
    if not path.exists():
        return processed
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            processed[int(entry["id"])] = entry
    return processed


def append_checkpoint(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def recipe_to_llm_input(row: dict | pd.Series, truncate_chars: int) -> dict[str, str]:
    return {
        "title": str(row["title"]),
        "ingredients": format_list_for_llm(row.get("ingredients", ""), truncate_chars),
        "directions": format_list_for_llm(row.get("directions", ""), truncate_chars),
        "ner": format_list_for_llm(row.get("ner", ""), truncate_chars),
    }


def build_checkpoint_entry(
    row: dict | pd.Series, result: RecipeQualityReview | dict
) -> dict:
    review_dict = (
        result.model_dump() if isinstance(result, RecipeQualityReview) else dict(result)
    )
    row_dict = row.to_dict() if isinstance(row, pd.Series) else dict(row)
    review_row = review_row_to_dict(row_dict, review_dict)
    recipe_id = int(row_dict["id"])
    return {
        "id": recipe_id,
        "needs_review": review_dict["needs_review"],
        "review": review_dict,
        "review_row": review_row,
    }


def error_review(exc: Exception) -> RecipeQualityReview:
    return RecipeQualityReview(
        needs_review=True,
        personal_name_in_title=False,
        title_content_mismatch=False,
        noisy_or_incoherent_content=False,
        reasons=[f"LLM error: {exc}"],
    )


def collect_flagged_rows(processed: dict[int, dict]) -> list[dict]:
    flagged = []
    seen_ids: set[int] = set()
    for entry in processed.values():
        if not entry.get("needs_review"):
            continue
        row = entry["review_row"]
        rid = int(row["id"])
        if rid in seen_ids:
            continue
        flagged.append(row)
        seen_ids.add(rid)
    flagged.sort(key=lambda r: int(r["id"]))
    return flagged


def write_review_csv(flagged_rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(flagged_rows).to_csv(output_path, index=False)


def pending_recipe_rows(
    df: pd.DataFrame,
    processed: dict[int, dict],
    limit: int | None,
) -> list[pd.Series]:
    pending: list[pd.Series] = []
    for _, row in df.iterrows():
        if int(row["id"]) in processed:
            continue
        pending.append(row)
        if limit is not None and len(pending) >= limit:
            break
    return pending


async def process_pending_in_waves(
    chain,
    pending: list,
    truncate_chars: int,
    wave_size: int,
    on_entry,
    desc: str = "Reviewing recipes",
) -> None:
    async def review_fn(row, tc: int):
        llm_input = recipe_to_llm_input(row, tc)
        try:
            return await chain.ainvoke(llm_input)
        except Exception as exc:
            return error_review(exc)

    await process_pending_pipeline(
        review_fn,
        pending,
        max_in_flight=wave_size,
        truncate_chars=truncate_chars,
        on_entry=on_entry,
        desc=desc,
    )


async def process_pending_pipeline(
    review_fn,
    pending: list,
    max_in_flight: int,
    truncate_chars: int,
    on_entry,
    checkpoint_path: Path | None = None,
    checkpoint_batch: int = 100,
    on_checkpoint_flush=None,
    desc: str = "Reviewing recipes",
) -> None:
    """Keep max_in_flight requests in flight; checkpoint writes off the event loop."""
    import asyncio

    from tqdm import tqdm

    semaphore = asyncio.Semaphore(max_in_flight)
    buffer: list[tuple] = []
    buffer_lock = asyncio.Lock()
    write_lock = asyncio.Lock()
    pbar = tqdm(total=len(pending), desc=desc)

    async def flush_buffer() -> None:
        async with buffer_lock:
            if not buffer:
                return
            batch = buffer
            buffer.clear()

        async with write_lock:

            def _write() -> None:
                if checkpoint_path is not None:
                    for _row, entry in batch:
                        append_checkpoint(checkpoint_path, entry)
                if on_checkpoint_flush is not None:
                    on_checkpoint_flush()

            await asyncio.to_thread(_write)

    async def process_one(row) -> None:
        async with semaphore:
            result = await review_fn(row, truncate_chars)
        entry = build_checkpoint_entry(row, result)
        on_entry(row, entry)
        if checkpoint_path is not None:
            async with buffer_lock:
                buffer.append((row, entry))
                should_flush = len(buffer) >= checkpoint_batch
            if should_flush:
                await flush_buffer()
        pbar.update(1)

    try:
        await asyncio.gather(*[process_one(row) for row in pending])
        await flush_buffer()
    finally:
        pbar.close()

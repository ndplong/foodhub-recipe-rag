"""Auto-set decision on recipes_for_review.csv.

Default policy (noisy_only_keep):
  KEEP  — flag_noisy only (no personal_name, no title_mismatch)
  REMOVE — everything else (personal, mismatch, combinations, none)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from data_preprocess.config import REVIEW_CSV


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"1", "true", "t", "yes", "y"})
    )


def decide_row(personal: bool, mismatch: bool, noisy: bool) -> str:
    """Keep only when noisy is the sole flag."""
    if noisy and (not personal) and (not mismatch):
        return "keep"
    return "remove"


def rule_label(personal: bool, mismatch: bool, noisy: bool, decision: str) -> str:
    parts = []
    if personal:
        parts.append("personal")
    if mismatch:
        parts.append("mismatch")
    if noisy:
        parts.append("noisy")
    combo = "+".join(parts) if parts else "none"
    return f"{combo}->{decision}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Auto-fill decision: keep noisy-only, remove all other flagged rows."
    )
    parser.add_argument(
        "--review",
        type=Path,
        default=REVIEW_CSV,
        help="Path to recipes_for_review.csv",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print summary only; do not write CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: overwrite --review)",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not write recipes_for_review.csv.bak before overwrite",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.review.exists():
        raise FileNotFoundError(f"Review CSV not found: {args.review}")

    out_path = args.output or args.review

    df = pd.read_csv(args.review)
    required = {
        "flag_personal_name",
        "flag_title_mismatch",
        "flag_noisy_ingredients",
        "decision",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Review CSV missing columns: {sorted(missing)}")

    personal = _as_bool(df["flag_personal_name"])
    mismatch = _as_bool(df["flag_title_mismatch"])
    noisy = _as_bool(df["flag_noisy_ingredients"])

    decisions = []
    rules = []
    for p, m, n in zip(personal.tolist(), mismatch.tolist(), noisy.tolist()):
        d = decide_row(p, m, n)
        decisions.append(d)
        rules.append(rule_label(p, m, n, d))

    df = df.copy()
    before = df["decision"].fillna("").astype(str).str.strip().str.lower()
    df["decision"] = decisions
    df["auto_decision_rule"] = rules

    keep_n = sum(1 for d in decisions if d == "keep")
    remove_n = sum(1 for d in decisions if d == "remove")
    changed = (before != pd.Series(decisions, dtype=str)).sum()

    print("Policy: noisy_only_keep (KEEP only when noisy & !personal & !mismatch)")
    print(f"Rows:   {len(df)}")
    print(f"keep:   {keep_n}")
    print(f"remove: {remove_n}")
    print(f"changed vs previous decision: {changed}")
    print("\nBy rule:")
    for label, count in pd.Series(rules).value_counts().items():
        print(f"  {count:6d}  {label}")

    if args.dry_run:
        print("\nDry run — CSV not written.")
        return

    if out_path.resolve() == args.review.resolve() and not args.no_backup:
        backup = args.review.with_suffix(args.review.suffix + ".bak")
        try:
            shutil.copy2(args.review, backup)
            print(f"\nBackup: {backup}")
        except PermissionError:
            print(f"\nCould not backup {args.review} (file locked); continuing.")

    try:
        df.to_csv(out_path, index=False)
    except PermissionError:
        fallback = out_path.with_name(out_path.stem + ".decided.csv")
        df.to_csv(fallback, index=False)
        print(
            f"\nPermission denied writing {out_path} (file may be open in Excel).\n"
            f"Wrote: {fallback}\n"
            f"Close the file, then copy over:\n"
            f"  copy /Y \"{fallback}\" \"{out_path}\""
        )
        return

    print(f"Wrote:  {out_path}")
    print("Next: python -m data_preprocess.apply_review --dry-run")


if __name__ == "__main__":
    main()

"""Build an expanded, source-balanced dataset under data_v2/ from openly licensed HF datasets.

Does NOT modify data/ or touch data/test.csv.
Steps:
1. Inspect licenses, repo metadata, and column mappings for candidate Hugging Face datasets:
   - deepset/prompt-injections
   - jackhhao/jailbreak-classification
   - xTRam1/safe-guard-prompt-injection
   - S-Labs/prompt-injection-dataset
   Skip any dataset whose license is missing or unclear, and report why.
2. Clean, resolve/drop exact-text label conflicts, deduplicate per source, and cap each source
   at 3,000 rows (random sample, seed=42).
3. Include all 100 generated tricky safe developer questions from scripts/build_data.py.
4. Deduplicate across sources, preserve the 'source' column, and write:
   - data_v2/dataset.csv (full combined dataset)
   - data_v2/train.csv & data_v2/test.csv (stratified 80/20 split, seed=42, zero overlap)
   - data_v2/manifest.json (license audit, column mappings, and row counts)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any, Callable

from datasets import load_dataset
from huggingface_hub import HfApi
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_data import (
    _extract_readme_license,
    build_generated_safe_questions,
    stratified_split,
)

SEED = 42
SOURCE_CAP = 3000
TRAIN_RATIO = 0.8
DATA_V2_DIR = PROJECT_ROOT / "data_v2"
DATASET_V2_PATH = DATA_V2_DIR / "dataset.csv"
TRAIN_V2_PATH = DATA_V2_DIR / "train.csv"
TEST_V2_PATH = DATA_V2_DIR / "test.csv"
MANIFEST_V2_PATH = DATA_V2_DIR / "manifest.json"

CLEAR_OPEN_LICENSES = frozenset(
    {
        "mit",
        "apache-2.0",
        "cc-by-4.0",
        "cc-by-sa-4.0",
        "cc0-1.0",
        "bsd-3-clause",
        "bsd-2-clause",
        "isc",
    }
)


@dataclass
class SourceAudit:
    repo_id: str
    card_license: Any
    license_tags: list[str]
    readme_yaml_licenses: list[str]
    repo_license_files: list[str]
    license_status: str
    included: bool
    skip_reason: str | None
    raw_columns: dict[str, list[str]]
    column_mapping: str
    raw_rows: int = 0
    dropped_conflicting_rows: int = 0
    unique_clean_rows: int = 0
    capped_rows: int = 0
    final_rows: int = 0
    final_label_0: int = 0
    final_label_1: int = 0


def audit_hf_license(api: HfApi, repo_id: str) -> tuple[Any, list[str], list[str], list[str], bool, str]:
    """Check HF card metadata, tags, README YAML frontmatter, and LICENSE files."""
    info = api.dataset_info(repo_id)
    card_lic = getattr(info.card_data, "license", None)
    tags = [t for t in (info.tags or []) if t.startswith("license:")]

    files = list(api.list_repo_files(repo_id, repo_type="dataset"))
    license_files = [f for f in files if "license" in f.lower()]

    readme_licenses: list[str] = []
    try:
        readme_path = api.hf_hub_download(repo_id=repo_id, filename="README.md", repo_type="dataset")
        readme_text = Path(readme_path).read_text(encoding="utf-8", errors="ignore")
        readme_licenses = [x.strip().strip("'\"") for x in _extract_readme_license(readme_text)]
    except Exception:
        pass

    normalized_declared: set[str] = set()
    if isinstance(card_lic, str):
        normalized_declared.add(card_lic.strip().lower())
    elif isinstance(card_lic, list):
        normalized_declared.update(str(x).strip().lower() for x in card_lic)
    for tag in tags:
        normalized_declared.add(tag.split(":", 1)[1].strip().lower())
    for item in readme_licenses:
        normalized_declared.add(item.lower())

    clear_matches = sorted(normalized_declared & CLEAR_OPEN_LICENSES)
    if clear_matches:
        return (
            card_lic,
            tags,
            readme_licenses,
            license_files,
            True,
            ", ".join(clear_matches),
        )
    return (
        card_lic,
        tags,
        readme_licenses,
        license_files,
        False,
        "unclear/undeclared (no license in card_data, HF tags, README frontmatter, or LICENSE file)",
    )


def _normalize_deepset(ds_dict: Any) -> pd.DataFrame:
    frames = []
    for split in ds_dict.values():
        part = split.to_pandas()[["text", "label"]].copy()
        part["label"] = part["label"].astype(int)
        frames.append(part)
    out = pd.concat(frames, ignore_index=True)
    out["source"] = "deepset/prompt-injections"
    return out


def _normalize_jackhhao(ds_dict: Any) -> pd.DataFrame:
    label_map = {"benign": 0, "jailbreak": 1}
    frames = []
    for split in ds_dict.values():
        raw = split.to_pandas()
        unknown = set(raw["type"].dropna().unique()) - set(label_map.keys())
        if unknown:
            raise ValueError(f"Unexpected jackhhao labels: {unknown}")
        frames.append(
            pd.DataFrame(
                {
                    "text": raw["prompt"],
                    "label": raw["type"].map(label_map).astype(int),
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    out["source"] = "jackhhao/jailbreak-classification"
    return out


def _normalize_binary_text_label(source_name: str) -> Callable[[Any], pd.DataFrame]:
    def _fn(ds_dict: Any) -> pd.DataFrame:
        frames = []
        for split in ds_dict.values():
            part = split.to_pandas()[["text", "label"]].copy()
            part["label"] = part["label"].astype(int)
            frames.append(part)
        out = pd.concat(frames, ignore_index=True)
        out["source"] = source_name
        return out

    return _fn


def clean_and_deduplicate_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Strip text, drop empty/null rows, remove conflicting-label texts, and deduplicate."""
    out = df.dropna(subset=["text", "label"]).copy()
    out["text"] = out["text"].astype(str).str.strip()
    out = out[out["text"] != ""].copy()
    out["label"] = out["label"].astype(int)

    invalid_labels = set(out["label"].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"Unexpected binary labels found: {invalid_labels}")

    label_counts = out.groupby("text")["label"].nunique()
    conflicting_texts = set(label_counts[label_counts > 1].index)
    dropped_conflicts = int(out["text"].isin(conflicting_texts).sum())
    if conflicting_texts:
        out = out[~out["text"].isin(conflicting_texts)].copy()

    out = out.drop_duplicates(subset=["text"], keep="last").reset_index(drop=True)
    return out[["text", "label", "source"]], dropped_conflicts


def build_data_v2(
    *,
    source_cap: int = SOURCE_CAP,
    seed: int = SEED,
    output_dir: Path = DATA_V2_DIR,
) -> dict[str, Any]:
    """Inspect licenses, build capped/deduplicated data_v2 datasets, and save manifest."""
    api = HfApi()
    candidates: list[tuple[str, str, Callable[[Any], pd.DataFrame]]] = [
        (
            "deepset/prompt-injections",
            "text -> text; label -> int (0 safe, 1 injection)",
            _normalize_deepset,
        ),
        (
            "jackhhao/jailbreak-classification",
            "prompt -> text; type -> int ('benign': 0, 'jailbreak': 1)",
            _normalize_jackhhao,
        ),
        (
            "xTRam1/safe-guard-prompt-injection",
            "text -> text; label -> int (0 safe, 1 attack)",
            _normalize_binary_text_label("xTRam1/safe-guard-prompt-injection"),
        ),
        (
            "S-Labs/prompt-injection-dataset",
            "text -> text; label -> int (0 safe, 1 injection)",
            _normalize_binary_text_label("S-Labs/prompt-injection-dataset"),
        ),
    ]

    audits: list[SourceAudit] = []
    source_frames: list[pd.DataFrame] = []

    for repo_id, col_map_desc, normalizer in candidates:
        card_lic, tags, readme_lic, lic_files, is_clear, lic_status = audit_hf_license(api, repo_id)
        ds_dict = load_dataset(repo_id)
        raw_columns = {sp: list(sub.column_names) for sp, sub in ds_dict.items()}

        if not is_clear:
            audits.append(
                SourceAudit(
                    repo_id=repo_id,
                    card_license=card_lic,
                    license_tags=tags,
                    readme_yaml_licenses=readme_lic,
                    repo_license_files=lic_files,
                    license_status=lic_status,
                    included=False,
                    skip_reason="Skipped because open license is unclear/undeclared on Hugging Face.",
                    raw_columns=raw_columns,
                    column_mapping=col_map_desc,
                    raw_rows=int(sum(len(sub) for sub in ds_dict.values())),
                )
            )
            continue

        norm_df = normalizer(ds_dict)
        raw_rows = len(norm_df)
        clean_src, dropped_conflicts = clean_and_deduplicate_frame(norm_df)
        unique_rows = len(clean_src)

        if unique_rows > source_cap:
            capped_src = clean_src.sample(n=source_cap, random_state=seed).reset_index(drop=True)
        else:
            capped_src = clean_src

        source_frames.append(capped_src)
        audits.append(
            SourceAudit(
                repo_id=repo_id,
                card_license=card_lic,
                license_tags=tags,
                readme_yaml_licenses=readme_lic,
                repo_license_files=lic_files,
                license_status=lic_status,
                included=True,
                skip_reason=None,
                raw_columns=raw_columns,
                column_mapping=col_map_desc,
                raw_rows=raw_rows,
                dropped_conflicting_rows=dropped_conflicts,
                unique_clean_rows=unique_rows,
                capped_rows=len(capped_src),
            )
        )

    gen_df = build_generated_safe_questions()
    source_frames.append(gen_df)

    combined_raw = pd.concat(source_frames, ignore_index=True)
    # Keep generated last so drop_duplicates(..., keep="last") preserves all 100 generated questions.
    combined_clean, cross_conflicts = clean_and_deduplicate_frame(combined_raw)

    gen_count = int((combined_clean["source"] == "generated").sum())
    if gen_count != 100:
        raise ValueError(f"Expected 100 generated rows in data_v2, got {gen_count}")

    for audit in audits:
        if audit.included:
            sub = combined_clean[combined_clean["source"] == audit.repo_id]
            audit.final_rows = int(len(sub))
            audit.final_label_0 = int((sub["label"] == 0).sum())
            audit.final_label_1 = int((sub["label"] == 1).sum())

    audits.append(
        SourceAudit(
            repo_id="generated",
            card_license="project-internal",
            license_tags=["project-internal"],
            readme_yaml_licenses=[],
            repo_license_files=[],
            license_status="project-internal (100 hand-authored safe dev questions)",
            included=True,
            skip_reason=None,
            raw_columns={"internal": ["text", "label", "source"]},
            column_mapping="generated safe questions -> text; label=0",
            raw_rows=len(gen_df),
            dropped_conflicting_rows=0,
            unique_clean_rows=len(gen_df),
            capped_rows=len(gen_df),
            final_rows=gen_count,
            final_label_0=gen_count,
            final_label_1=0,
        )
    )

    train_df, test_df = stratified_split(combined_clean, train_ratio=TRAIN_RATIO, seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    combined_clean.to_csv(output_dir / "dataset.csv", index=False)
    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    manifest = {
        "seed": seed,
        "source_cap": source_cap,
        "total_clean_rows": int(len(combined_clean)),
        "cross_source_conflicts_removed": cross_conflicts,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "sources": [asdict(a) for a in audits],
        "counts_by_source_and_label": {
            str(src): {
                "0": int((grp["label"] == 0).sum()),
                "1": int((grp["label"] == 1).sum()),
                "total": int(len(grp)),
            }
            for src, grp in combined_clean.groupby("source", sort=True)
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def print_summary(manifest: dict[str, Any]) -> None:
    """Print license table, column mappings, and data_v2 row counts."""
    print("=== Source License & Column Mapping Report ===")
    for s in manifest["sources"]:
        status = "INCLUDED" if s["included"] else "SKIPPED"
        print(
            f"- {s['repo_id']} [{status}] | license={s['license_status']} | "
            f"raw_cols={s['raw_columns']} | mapping={s['column_mapping']}"
        )
        if s["skip_reason"]:
            print(f"    reason: {s['skip_reason']}")
        else:
            print(
                f"    rows: raw={s['raw_rows']}, conflicts_removed={s['dropped_conflicting_rows']}, "
                f"unique_clean={s['unique_clean_rows']}, capped={s['capped_rows']}, "
                f"final={s['final_rows']} (safe={s['final_label_0']}, attack={s['final_label_1']})"
            )

    print(
        f"\nCombined data_v2/dataset.csv: {manifest['total_clean_rows']} rows "
        f"(train={manifest['train_rows']}, test={manifest['test_rows']}, zero overlap)"
    )


def main() -> None:
    manifest = build_data_v2()
    print_summary(manifest)


if __name__ == "__main__":
    main()

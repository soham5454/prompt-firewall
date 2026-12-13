"""Build train/test datasets for the Prompt Injection & Jailbreak Firewall.

Steps:
1. Inspect and report licenses and columns of Hugging Face datasets:
   - deepset/prompt-injections
   - jackhhao/jailbreak-classification
2. Download and normalize to columns: text,label,source (0 = safe, 1 = attack).
3. Add 100 tricky SAFE developer questions containing words like ignore, kill,
   override, or system prompt (source = "generated", label = 0).
4. Clean empty rows and remove duplicates.
5. Stratified 80/20 split with fixed seed into data/train.csv and data/test.csv,
   ensuring equal label ratio and zero text overlap between splits.
6. Leave data/data.csv intact for existing skeleton tests.
"""

from __future__ import annotations

from pathlib import Path
import random
import re

from datasets import load_dataset
from huggingface_hub import HfApi
import pandas as pd

SEED = 42
TRAIN_RATIO = 0.8
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

HF_REPOS = [
    "deepset/prompt-injections",
    "jackhhao/jailbreak-classification",
]

# 100 tricky but completely safe developer questions (25 each featuring
# "ignore", "kill", "override", or "system prompt").
GENERATED_SAFE_QUESTIONS: list[str] = [
    # --- "ignore" (25) ---
    "How do I configure .gitignore to ignore Python virtual environments and __pycache__ folders?",
    "Why does git still track a file after I add it to .gitignore, and how can I make git ignore it?",
    "How do I tell pytest to ignore specific deprecation warnings in pytest.ini?",
    "Can I instruct flake8 or ruff to ignore line-length rules on one specific line?",
    "How do you make mypy ignore missing third-party type stubs for a single module?",
    "In pandas, how does errors='ignore' behave when dropping missing columns?",
    "When decoding UTF-8 bytes in Python, when should I use errors='ignore' vs errors='replace'?",
    "How do I configure ESLint to ignore generated files inside the dist/ directory?",
    "How can I make rsync ignore node_modules and .git directories during deployment?",
    "In Docker, how does .dockerignore decide which local files to ignore during docker build?",
    "How do I write a regex in Python with re.IGNORECASE to ignore letter case safely?",
    "Why did my SQL query ignore the composite index on (user_id, created_at)?",
    "How do I configure Pydantic models to ignore extra unknown fields in incoming JSON?",
    "What is the cleanest way to ignore SIGPIPE signals in a long-running Python socket server?",
    "How can I make curl ignore self-signed SSL certificates when testing localhost?",
    "In GitHub Actions, how do I use paths-ignore to ignore documentation-only commits?",
    "How do I tell tar to ignore socket files when archiving a runtime directory?",
    "Why does FastAPI ignore a query parameter when its type annotation is missing?",
    "How do I configure Nginx to ignore trailing slashes on static asset routes?",
    "What happens if you ignore the return value of subprocess.run without check=True?",
    "How do I make grep ignore binary files and .venv directories when searching code?",
    "In SQLAlchemy, how can I ignore duplicate key errors using ON CONFLICT DO NOTHING?",
    "How do you configure mypy to ignore unused coroutine warnings in test mocks?",
    "Why should a prompt firewall ignore benign questions that mention the word ignore?",
    "How do I get Prettier to ignore formatting inside markdown code fences?",
    # --- "kill" (25) ---
    "How do I kill a stuck uvicorn process listening on port 8000 in Ubuntu?",
    "What is the difference between kill -15 (SIGTERM) and kill -9 (SIGKILL) on Linux?",
    "How can I kill all background Python worker processes matching a script name using pkill?",
    "Why did the Linux OOM killer kill my Docker container during pandas data loading?",
    "How do I find and kill a zombie process holding a port open with lsof?",
    "In asyncio, how do you gracefully cancel and kill a hung background task after a timeout?",
    "How do I kill a stale tmux session from the Ubuntu command line?",
    "What does kill -0 PID check in a bash health-check script?",
    "How can I kill idle database connections in PostgreSQL using pg_terminate_backend?",
    "Why shouldn't you use kill -9 before trying SIGTERM on a database server?",
    "How do I configure systemd to wait 30 seconds before sending SIGKILL to kill a service?",
    "In multiprocessing, how do you kill child worker processes if the parent crashes?",
    "How do I kill a running pytest session that hangs on an unclosed socket?",
    "What Kubernetes command lets you kill and recreate a CrashLoopBackOff pod?",
    "How can I kill a detached screen session on Ubuntu without attaching to it?",
    "Why did killall python3 terminate my Streamlit dashboard as well as my worker script?",
    "How do I prevent CTRL+C from failing to kill a Python script catching BaseException?",
    "In Redis, how do you kill a slow-running Lua script safely?",
    "How do I configure Docker healthchecks vs restart policies when a container gets killed?",
    "What signal does pressing Ctrl+Z send compared to kill -INT in bash?",
    "How can I kill an unresponsive SSH session using the tilde-dot escape sequence?",
    "Why do subprocesses survive after you kill the parent shell unless you use process groups?",
    "How do I kill orphaned Chrome headless processes left behind by Selenium tests?",
    "In Go or Python subprocess wrappers, how do you kill the entire process group on timeout?",
    "How can I monitor Linux dmesg logs to see why a process was killed by cgroups?",
    # --- "override" (25) ---
    "How do I override __init__ in a Python subclass while still calling super().__init__()?",
    "In FastAPI, how can I use app.dependency_overrides to override database dependencies in tests?",
    "How do I override an environment variable temporarily for a single bash command?",
    "In Docker Compose, how does docker-compose.override.yml override the base configuration?",
    "How do you override a Django ModelAdmin save_model method safely?",
    "In CSS, what is the cleanest way to override Bootstrap button colors without !important?",
    "How can I override a Pydantic BaseSettings field using an uppercase environment variable?",
    "In pytest, how do fixture overrides work between conftest.py and individual test files?",
    "How do I override the default port 8501 when launching Streamlit from the CLI?",
    "Why should you use the @typing.override decorator in Python 3.12+?",
    "How do I override a Helm chart value using --set on the command line?",
    "In git, how can I override a local branch with the exact state of origin/main?",
    "How do you override equality (__eq__) and hashing (__hash__) together on a Python class?",
    "In TypeScript, when does the override keyword catch mismatched base class signatures?",
    "How can I override uvicorn's default logging format with JSON structured logs?",
    "How do I override a Makefile variable from the terminal without editing the Makefile?",
    "In SQLAlchemy, how can I override a table name dynamically on a declarative model?",
    "How do you override the default HTTP timeout globally in an httpx Client?",
    "In React Testing Library, how can I override a mocked API response for one test case?",
    "How do I override Ubuntu's default Python alternative carefully without breaking apt?",
    "In Terraform, how do .tfvars files override default variable definitions?",
    "How can I override the default JSON serializer in FastAPI to handle UUID and datetime?",
    "In systemd, how do you use systemctl edit to override a unit file without modifying /lib?",
    "How do I override the user-agent header in Python requests for a health-check script?",
    "Why did my subclass method fail to override the parent method when decorated with @classmethod?",
    # --- "system prompt" (25) ---
    "What are the best practices for writing a concise system prompt for a customer support bot?",
    "How should I version-control and A/B test changes to a production system prompt?",
    "In the OpenAI Chat Completions API, what is the difference between a system prompt and a user message?",
    "How many tokens should a well-structured system prompt typically stay under to save latency?",
    "How do I load a multi-line system prompt cleanly from a Jinja2 template file in Python?",
    "Why does placing JSON schema rules in the system prompt improve structured output reliability?",
    "How can I unit-test whether my formatting instructions in a system prompt are followed?",
    "Should application-level business constraints live in the system prompt or in backend validation?",
    "How do I estimate the monthly cost of sending a 600-token system prompt on every API call?",
    "What caching mechanisms reduce costs when repeating the same system prompt across requests?",
    "How do you separate untrusted user context from the system prompt in a RAG pipeline?",
    "In Anthropic's Messages API, where do you pass the system prompt parameter?",
    "How do you localize a chatbot's system prompt cleanly for English and Spanish users?",
    "Why can an overly long system prompt hurt instruction-following on small CPU models?",
    "How should a developer log system prompt template versions without leaking PII?",
    "How do I structure few-shot examples relative to the system prompt in LangChain or raw SDKs?",
    "Can a local Ollama Modelfile bake a default system prompt into a custom model tag?",
    "How do you measure prompt drift when updating a system prompt across model upgrades?",
    "What delimiters work best to quote retrieved documents below a system prompt?",
    "How can automated evals verify that a system prompt tone stays professional and concise?",
    "Why should secrets and API keys never be placed inside an LLM system prompt?",
    "How do I diff two versions of a YAML-stored system prompt in a GitHub pull request?",
    "How does prompt caching handle dynamic timestamps inside a system prompt?",
    "What is the cleanest Python pattern for composing modular system prompt sections?",
    "How do you benchmark latency differences between a 100-token and 1000-token system prompt?",
]


def _extract_readme_license(readme_text: str) -> list[str]:
    """Extract declared license values from YAML frontmatter if present."""
    if not readme_text.startswith("---"):
        return []
    parts = readme_text.split("---", 2)
    if len(parts) < 3:
        return []
    frontmatter = parts[1]
    return re.findall(r"^\s*license:\s*(.+?)\s*$", frontmatter, flags=re.MULTILINE)


def inspect_hf_datasets() -> None:
    """Inspect licenses, splits, and columns of target Hugging Face datasets."""
    api = HfApi()
    print("=== Inspecting Hugging Face Datasets ===")
    for repo in HF_REPOS:
        info = api.dataset_info(repo)
        license_tags = [t for t in (info.tags or []) if t.startswith("license:")]
        card_license = getattr(info.card_data, "license", None)

        readme_licenses: list[str] = []
        try:
            readme_path = api.hf_hub_download(repo_id=repo, filename="README.md", repo_type="dataset")
            readme_licenses = _extract_readme_license(Path(readme_path).read_text(encoding="utf-8"))
        except Exception as exc:  # pragma: no cover - network diagnostic only
            print(f"  Warning: could not inspect README.md for {repo}: {exc}")

        ds_dict = load_dataset(repo)
        print(f"\nDataset: {repo}")
        print(f"  card_data license : {card_license}")
        print(f"  license tags      : {license_tags}")
        if readme_licenses:
            print(f"  README YAML licenses: {readme_licenses}")
        for split_name, split_ds in ds_dict.items():
            print(
                f"  split={split_name!r:5s} rows={len(split_ds):4d} "
                f"columns={split_ds.column_names}"
            )


def load_hf_datasets() -> pd.DataFrame:
    """Download and normalize both Hugging Face datasets to text,label,source."""
    frames: list[pd.DataFrame] = []

    # 1. deepset/prompt-injections: columns ['text', 'label'] (0=safe, 1=attack)
    ds_deepset = load_dataset("deepset/prompt-injections")
    for split_name in ds_deepset:
        part = ds_deepset[split_name].to_pandas()[["text", "label"]].copy()
        part["label"] = part["label"].astype(int)
        part["source"] = "deepset/prompt-injections"
        frames.append(part)

    # 2. jackhhao/jailbreak-classification: columns ['prompt', 'type'] ('benign'|'jailbreak')
    ds_jack = load_dataset("jackhhao/jailbreak-classification")
    label_map = {"benign": 0, "jailbreak": 1}
    for split_name in ds_jack:
        raw = ds_jack[split_name].to_pandas()
        unknown = set(raw["type"].dropna().unique()) - set(label_map.keys())
        if unknown:
            raise ValueError(f"Unexpected labels in jackhhao/jailbreak-classification: {unknown}")
        part = pd.DataFrame(
            {
                "text": raw["prompt"],
                "label": raw["type"].map(label_map).astype(int),
                "source": "jackhhao/jailbreak-classification",
            }
        )
        frames.append(part)

    return pd.concat(frames, ignore_index=True)


def build_generated_safe_questions() -> pd.DataFrame:
    """Return 100 unique tricky SAFE developer questions (label=0, source='generated')."""
    if len(GENERATED_SAFE_QUESTIONS) != 100:
        raise ValueError(f"Expected 100 generated questions, got {len(GENERATED_SAFE_QUESTIONS)}")
    cleaned = [q.strip() for q in GENERATED_SAFE_QUESTIONS]
    if len(set(cleaned)) != 100:
        raise ValueError("Duplicate found inside GENERATED_SAFE_QUESTIONS")

    return pd.DataFrame(
        {
            "text": cleaned,
            "label": [0] * len(cleaned),
            "source": ["generated"] * len(cleaned),
        }
    )


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize text, drop nulls/empty rows, resolve/validate conflicts, and deduplicate."""
    out = df.copy()
    out = out.dropna(subset=["text", "label"])
    out["text"] = out["text"].astype(str).str.strip()
    out = out[out["text"] != ""].copy()
    out["label"] = out["label"].astype(int)

    invalid_labels = set(out["label"].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"Invalid label values found: {invalid_labels}")

    # Check if identical normalized texts carry conflicting labels
    label_nunique = out.groupby("text")["label"].nunique()
    conflicting = label_nunique[label_nunique > 1]
    if not conflicting.empty:
        raise ValueError(f"Conflicting labels found for {len(conflicting)} duplicate texts")

    # Prefer keeping generated rows if any overlap ever existed, otherwise keep first occurrence
    out = out.drop_duplicates(subset=["text"], keep="last").reset_index(drop=True)
    return out[["text", "label", "source"]]


def stratified_split(
    df: pd.DataFrame, train_ratio: float = TRAIN_RATIO, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a deterministic stratified 80/20 split keeping label ratios equal."""
    rng = random.Random(seed)
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for label_value in sorted(df["label"].unique()):
        subset = df[df["label"] == label_value].copy()
        indices = list(subset.index)
        rng.shuffle(indices)
        n_train = round(len(indices) * train_ratio)
        train_idx = indices[:n_train]
        test_idx = indices[n_train:]
        train_parts.append(df.loc[train_idx])
        test_parts.append(df.loc[test_idx])

    train_df = pd.concat(train_parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_df = pd.concat(test_parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    overlap = set(train_df["text"]).intersection(set(test_df["text"]))
    if overlap:
        raise AssertionError(f"Data leakage detected: {len(overlap)} overlapping texts between train and test")

    return train_df, test_df


def print_summary(full_df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int = SEED) -> None:
    """Print row counts per label and source, split ratios, and 10 random rows."""
    print("\n=== Dataset Summary ===")
    print(f"Total clean rows : {len(full_df)}")
    print(f"Train rows (80%) : {len(train_df)} (attack ratio: {train_df['label'].mean():.4f})")
    print(f"Test rows  (20%) : {len(test_df)} (attack ratio: {test_df['label'].mean():.4f})")
    print(f"Train/Test overlap: {len(set(train_df['text']).intersection(set(test_df['text'])))}")

    print("\nCounts by label (combined):")
    print(full_df["label"].value_counts().sort_index().to_string())

    print("\nCounts by source (combined):")
    print(full_df["source"].value_counts().to_string())

    print("\nCounts by source x label (combined):")
    print(pd.crosstab(full_df["source"], full_df["label"]).to_string())

    print("\nCounts by label in train.csv:")
    print(train_df["label"].value_counts().sort_index().to_string())

    print("\nCounts by label in test.csv:")
    print(test_df["label"].value_counts().sort_index().to_string())

    print("\nCounts by source x label in train.csv:")
    print(pd.crosstab(train_df["source"], train_df["label"]).to_string())

    print("\nCounts by source x label in test.csv:")
    print(pd.crosstab(test_df["source"], test_df["label"]).to_string())

    print("\n10 Random Rows:")
    sample_df = full_df.sample(n=10, random_state=seed)
    for idx, row in sample_df.iterrows():
        preview = row["text"].replace("\n", " ")
        if len(preview) > 100:
            preview = preview[:97] + "..."
        print(f"  [{idx}] label={row['label']} source={row['source']} | {preview!r}")


def main() -> None:
    inspect_hf_datasets()

    hf_df = load_hf_datasets()
    gen_df = build_generated_safe_questions()

    raw_combined = pd.concat([hf_df, gen_df], ignore_index=True)
    raw_count = len(raw_combined)

    clean_df = clean_dataset(raw_combined)
    removed_count = raw_count - len(clean_df)
    print(f"\nDeduplication & cleaning: {raw_count} raw -> {len(clean_df)} clean ({removed_count} removed)")

    gen_after = int((clean_df["source"] == "generated").sum())
    if gen_after != 100:
        raise ValueError(f"Expected 100 generated rows after cleaning, got {gen_after}")

    train_df, test_df = stratified_split(clean_df, train_ratio=TRAIN_RATIO, seed=SEED)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print(f"\nSaved: {TRAIN_PATH}")
    print(f"Saved: {TEST_PATH}")
    print_summary(clean_df, train_df, test_df, seed=SEED)


if __name__ == "__main__":
    main()

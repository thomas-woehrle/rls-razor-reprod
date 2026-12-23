"""BIRD text-to-SQL formatting, schema serialization, parsing, and execution.

Provides a single shared ``format_prompt(schema, evidence, question)`` used by
both the training data preparation and the evaluation harness so train/eval
formatting stays strictly identical.

For ``Qwen/Qwen3-4B-Thinking-2507``, the Jinja chat template automatically
injects ``<|im_start|>assistant\\n<think>\\n`` when ``add_generation_prompt=True``.
To train on non-reasoning SQL targets with an empty think block and zero BPE
boundary mismatch under TRL ``completion_only_loss=True``, ``format_for_sft``
renders plain string ``prompt`` (ending at ``<think>\\n``) and ``completion``
(starting at ``</think>\\n\\n```sql...```` + EOS).
"""

from __future__ import annotations

import fcntl
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

BIRD_HF_DB_REPO = "prem-research/birdbench"

USER_INSTRUCTIONS = (
    "You are an expert SQLite database engineer. Given the database schema, "
    "optional evidence/hints, and a natural-language question, write a valid "
    "SQLite query that answers the question.\n"
    "Return your final SQL query inside a single fenced ```sql ... ``` code block."
)

_SQL_FENCE_RE = re.compile(r"```(?:sql|sqlite)\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)```", re.DOTALL)


def _format_cell(value: Any, max_chars: int = 100) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        text = f"<BLOB {len(value)} bytes>"
    else:
        text = str(value).replace("\r", " ").replace("\n", " ")
    if len(text) > max_chars:
        text = text[: max_chars - 3] + "..."
    return text


def serialize_sqlite_schema(
    db_path: str | Path,
    *,
    sample_rows: int = 2,
    max_cell_chars: int = 100,
) -> str:
    """Serialize a SQLite database as CREATE TABLE DDL + optional sample rows."""
    db_path = Path(db_path).resolve()
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        )
        tables = cur.fetchall()
        blocks: list[str] = []
        for table_name, create_sql in tables:
            if not create_sql:
                continue
            ddl = create_sql.strip()
            if not ddl.endswith(";"):
                ddl += ";"
            lines = [ddl]
            if sample_rows > 0:
                escaped = table_name.replace('"', '""')
                try:
                    cur.execute(f'SELECT * FROM "{escaped}" LIMIT ?', (sample_rows,))
                    rows = cur.fetchall()
                    cols = [desc[0] for desc in cur.description] if cur.description else []
                except sqlite3.Error:
                    rows = []
                    cols = []
                if rows and cols:
                    lines.append(f"/* Example rows from {table_name}:")
                    lines.append(" | ".join(cols))
                    for row in rows:
                        lines.append(" | ".join(_format_cell(v, max_cell_chars) for v in row))
                    lines.append("*/")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)
    finally:
        conn.close()


def format_prompt(schema: str, evidence: str | None, question: str) -> str:
    """Build the shared user prompt for BIRD training and evaluation."""
    parts = [
        USER_INSTRUCTIONS,
        "",
        "### Database Schema",
        schema.strip(),
    ]
    ev = "" if evidence is None else str(evidence).strip()
    if ev:
        parts.extend(["", "### Evidence", ev])
    parts.extend(["", "### Question", str(question).strip()])
    return "\n".join(parts)


def format_sql_completion(sql: str, eos_token: str) -> str:
    """Format an empty-think SQL completion following Qwen3's injected ``<think>\\n``."""
    return f"</think>\n\n```sql\n{sql.strip()}\n```{eos_token}\n"


def format_for_sft(row: dict[str, Any], tokenizer) -> dict[str, str]:
    """Render plain-string prompt/completion pair for TRL SFTTrainer.

    Using pre-rendered strings avoids the BPE ``\\n\\n`` merge across the
    ``<think>\\n`` / ``\\n</think>`` boundary that occurs when TRL tokenizes
    conversational messages with Qwen3-Thinking's chat template.
    """
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["user_prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    eos = tokenizer.eos_token or ""
    completion_text = format_sql_completion(row["sql"], eos_token=eos)
    return {"prompt": prompt_text, "completion": completion_text}


def extract_sql(text: str) -> str | None:
    """Extract the last fenced SQL block from ``text``."""
    matches = _SQL_FENCE_RE.findall(text)
    if matches:
        sql = matches[-1].strip()
        return sql if sql else None
    fallback = _ANY_FENCE_RE.findall(text)
    if fallback:
        sql = fallback[-1].strip()
        return sql if sql else None
    return None


def parse_think_and_sql(response: str) -> tuple[bool, str, str | None]:
    """Parse a Qwen3-Thinking generation (where ``<think>`` was in the prompt).

    Returns ``(has_valid_think, think_text, extracted_sql)``:
    - ``has_valid_think`` is True iff ``</think>`` is present and the reasoning
      block before it is non-empty.
    - ``think_text`` is the text inside the reasoning block (or the full
      response if ``</think>`` was never emitted).
    - ``extracted_sql`` is the last fenced SQL block *after* ``</think>`` (None
      if ``</think>`` is missing or no SQL block follows it).
    """
    close_tag = "</think>"
    if close_tag not in response:
        return False, response, None

    first_close = response.find(close_tag)
    think_raw = response[:first_close]
    if think_raw.lstrip().startswith("<think>"):
        think_raw = think_raw.lstrip()[len("<think>") :]
    think_text = think_raw.strip()
    has_valid_think = bool(think_text)

    last_close = response.rfind(close_tag)
    after_think = response[last_close + len(close_tag) :]
    sql = extract_sql(after_think)
    return has_valid_think, think_text, sql


def classify_sqlite_error(exc: Exception) -> str:
    """Map a SQLite execution exception to a diagnostic error category."""
    msg = str(exc).lower()
    if "interrupted" in msg or isinstance(exc, TimeoutError):
        return "timeout"
    if "syntax error" in msg or "incomplete input" in msg:
        return "syntax_error"
    if "no such column" in msg:
        return "no_such_column"
    if "no such table" in msg:
        return "no_such_table"
    return "other_error"


def execute_sql_with_timeout(
    db_path: str | Path,
    sql: str,
    *,
    timeout_s: float = 30.0,
) -> tuple[str, list[tuple[Any, ...]] | None, str | None]:
    """Execute ``sql`` read-only against ``db_path`` with a wall-clock timeout.

    Returns ``(status, rows, error_message)`` where ``status`` is ``"ok"`` or
    one of the categories returned by ``classify_sqlite_error``.
    """
    db_path = Path(db_path).resolve()
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout_s

    def _progress() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_progress, 10_000)
    try:
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        return "ok", rows, None
    except Exception as exc:
        return classify_sqlite_error(exc), None, str(exc)
    finally:
        conn.set_progress_handler(None, 0)
        conn.close()


def results_match(pred_rows: list[tuple[Any, ...]], gt_rows: list[tuple[Any, ...]]) -> bool:
    """Official BIRD Execution Accuracy comparison (order-insensitive set equality)."""
    return set(pred_rows) == set(gt_rows)


def download_bird_databases_hf(
    split: str,
    target_dir: str | Path,
    *,
    repo_id: str = BIRD_HF_DB_REPO,
) -> Path:
    """Download BIRD SQLite databases for ``split`` ('train' or 'dev') from Hugging Face.

    Uses ``huggingface_hub.snapshot_download`` against ``prem-research/birdbench``
    and symlinks/copies the ``.sqlite`` files into ``<target_dir>/<db_id>/<db_id>.sqlite``.
    """
    from huggingface_hub import snapshot_download

    if split == "train":
        subpath = "train/train_databases"
    elif split == "dev":
        subpath = "validation/dev_databases"
    else:
        raise ValueError(f"split must be 'train' or 'dev', got {split!r}")

    target = Path(target_dir)
    if target.exists() and any(target.rglob("*.sqlite")):
        existing = list(target.rglob("*.sqlite"))
        print(f"Using existing {len(existing)} SQLite DBs in {target}", flush=True)
        return target

    print(f"Downloading BIRD {split} SQLite DBs from hf://{repo_id}/{subpath} ...", flush=True)
    snap_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=[f"{subpath}/**/*.sqlite"],
        )
    )
    src_root = snap_dir / subpath
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    for sqlite_file in sorted(src_root.rglob("*.sqlite")):
        db_id = sqlite_file.stem
        dest = target / db_id / sqlite_file.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            os.symlink(sqlite_file.resolve(), dest)
        count += 1
    print(f"Prepared {count} SQLite databases in {target}", flush=True)
    return target


def ensure_bird_dev_databases(db_root: str | Path) -> Path:
    """Ensure BIRD dev SQLite databases exist locally, downloading from HF on-demand.

    Checks ``db_root`` first. If it does not contain any ``.sqlite`` files,
    falls back to a shared cluster cache next to ``HF_HOME`` (so concurrent
    eval jobs and separate git worktrees share one download) and acquires an
    ``fcntl.flock`` lock before calling ``download_bird_databases_hf('dev', ...)``.
    """
    requested = Path(db_root)
    if requested.exists() and any(requested.rglob("*.sqlite")):
        return requested

    hf_home = os.environ.get("HF_HOME")
    cache_root = Path(hf_home).parent / "bird" if hf_home else requested.parent
    target_dir = cache_root / "dev_databases"
    if target_dir.exists() and any(target_dir.rglob("*.sqlite")):
        return target_dir

    cache_root.mkdir(parents=True, exist_ok=True)
    lock_path = cache_root / ".dev_databases.lock"
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            if target_dir.exists() and any(target_dir.rglob("*.sqlite")):
                return target_dir
            download_bird_databases_hf("dev", target_dir)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
    return target_dir

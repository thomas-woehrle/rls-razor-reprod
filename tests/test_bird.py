"""Tests for BIRD schema serialization, formatting, parsing, SQL execution, and orch adapter."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from transformers import AutoTokenizer

from orch_adapters import parse_bird_results
from rls_razor.bird import (
    ensure_bird_dev_databases,
    execute_sql_with_timeout,
    format_for_sft,
    format_prompt,
    parse_think_and_sql,
    results_match,
    serialize_sqlite_schema,
)


def _make_sample_db(path: Path) -> Path:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE schools (id INTEGER PRIMARY KEY, name TEXT, score REAL)")
    conn.execute("INSERT INTO schools VALUES (1, 'Alpha High', 91.5)")
    conn.execute("INSERT INTO schools VALUES (2, 'Beta Academy', 84.0)")
    conn.execute(f"INSERT INTO schools VALUES (3, '{'X' * 200}', 77.0)")
    conn.commit()
    conn.close()
    return path


def test_serialize_sqlite_schema_ddl_and_sample_rows(tmp_path):
    db = _make_sample_db(tmp_path / "test.sqlite")
    schema = serialize_sqlite_schema(db, sample_rows=2, max_cell_chars=50)
    assert "CREATE TABLE schools" in schema
    assert "Alpha High" in schema
    assert "Beta Academy" in schema
    assert "X" * 200 not in schema


def test_format_prompt_includes_evidence_and_avoids_think():
    with_ev = format_prompt("CREATE TABLE t (a INT);", "a means age", "Max age?")
    assert "### Evidence\na means age" in with_ev
    assert "<think>" not in with_ev
    assert "</think>" not in with_ev

    no_ev = format_prompt("CREATE TABLE t (a INT);", "", "Max age?")
    assert "### Evidence" not in no_ev


def test_parse_think_and_sql_handles_qwen3_quirks():
    # Normal Qwen3-Thinking output: no opening <think>, intermediate SQL inside reasoning
    resp = (
        "Let me draft ```sql\nSELECT wrong FROM schools;\n``` wait no.\n"
        "</think>\n\n"
        "Here is the query:\n```sql\nSELECT name FROM schools WHERE score > 90;\n```"
    )
    valid, think, sql = parse_think_and_sql(resp)
    assert valid is True
    assert "Let me draft" in think
    assert sql == "SELECT name FROM schools WHERE score > 90;"

    # Empty think block (collapsed reasoning): valid_think is False, SQL still extracted
    collapsed = "</think>\n\n```sql\nSELECT COUNT(*) FROM schools;\n```"
    valid, think, sql = parse_think_and_sql(collapsed)
    assert valid is False
    assert think == ""
    assert sql == "SELECT COUNT(*) FROM schools;"

    # Truncated reasoning (missing </think>): valid_think is False, SQL is None
    truncated = "Still thinking about ```sql\nSELECT 1;\n``` and never closed"
    valid, _, sql = parse_think_and_sql(truncated)
    assert valid is False
    assert sql is None


def test_execute_sql_categories_and_timeout(tmp_path):
    db = _make_sample_db(tmp_path / "test.sqlite")

    status, rows, err = execute_sql_with_timeout(db, "SELECT name FROM schools WHERE score > 85")
    assert status == "ok" and err is None and rows is not None
    assert results_match(rows, [("Alpha High",)])

    status, _, _ = execute_sql_with_timeout(db, "SELEC name FROM schools")
    assert status == "syntax_error"

    status, _, _ = execute_sql_with_timeout(db, "SELECT nonexistent FROM schools")
    assert status == "no_such_column"

    status, _, _ = execute_sql_with_timeout(db, "SELECT * FROM no_table")
    assert status == "no_such_table"

    slow_sql = "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 100000000) SELECT COUNT(*) FROM cnt"
    status, _, _ = execute_sql_with_timeout(db, slow_sql, timeout_s=0.05)
    assert status == "timeout"


def test_qwen3_thinking_sft_token_prefix_alignment():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Thinking-2507", local_files_only=True)
    row = {
        "user_prompt": format_prompt("CREATE TABLE t (id INT);", "", "Count rows."),
        "sql": "SELECT COUNT(*) FROM t;",
    }
    formatted = format_for_sft(row, tok)
    prompt_ids = tok(formatted["prompt"], add_special_tokens=False)["input_ids"]
    full_ids = tok(formatted["prompt"] + formatted["completion"], add_special_tokens=False)["input_ids"]

    assert full_ids[: len(prompt_ids)] == prompt_ids
    assert tok.decode(prompt_ids).endswith("<|im_start|>assistant\n<think>\n")
    supervised = tok.decode(full_ids[len(prompt_ids) :])
    assert supervised.startswith("</think>\n\n```sql\nSELECT COUNT(*) FROM t;\n```")


def test_parse_bird_results(tmp_path):
    payload = {
        "ex_accuracy": 0.42,
        "ex_accuracy_std": 0.015,
        "pass_at_n": 0.55,
        "sql_error_rate": 0.12,
        "no_sql_rate": 0.02,
        "syntax_error_rate": 0.03,
        "no_such_column_rate": 0.05,
        "no_such_table_rate": 0.02,
        "timeout_rate": 0.01,
        "other_error_rate": 0.01,
        "valid_think_rate": 0.96,
        "mean_think_tokens": 512.3,
        "truncation_rate": 0.03,
        "num_total": 500,
    }
    (tmp_path / "eval_results.json").write_text(json.dumps(payload))
    parsed = parse_bird_results(tmp_path)
    assert parsed["ex_accuracy"] == 0.42
    assert parsed["ex_accuracy_std"] == 0.015
    assert parsed["valid_think_rate"] == 0.96
    assert parsed["mean_think_tokens"] == 512.3


def test_ensure_bird_dev_databases_uses_existing_or_shared_cache(tmp_path, monkeypatch):
    # Case 1: requested dir already has a sqlite DB -> returned directly
    local_dir = tmp_path / "local_dbs"
    (local_dir / "schools").mkdir(parents=True)
    _make_sample_db(local_dir / "schools" / "schools.sqlite")
    assert ensure_bird_dev_databases(local_dir) == local_dir

    # Case 2: requested dir missing, shared cache next to HF_HOME already populated
    hf_home = tmp_path / "cache" / "hf"
    shared_dbs = tmp_path / "cache" / "bird" / "dev_databases"
    (shared_dbs / "schools").mkdir(parents=True)
    _make_sample_db(shared_dbs / "schools" / "schools.sqlite")
    monkeypatch.setenv("HF_HOME", str(hf_home))
    assert ensure_bird_dev_databases(tmp_path / "nonexistent") == shared_dbs

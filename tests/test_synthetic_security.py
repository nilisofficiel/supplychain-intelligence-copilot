"""Données synthétiques déterministes + contrôles de sécurité du dépôt."""

from __future__ import annotations

import re
from pathlib import Path

from src.data.loader import load_bytes
from src.data.synthetic import generate
from src.data.validator import validate

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_generation_is_deterministic():
    a, _ = generate(seed=1)
    b, _ = generate(seed=1)
    assert a.equals(b)
    c, _ = generate(seed=2)
    assert not a.equals(c)


def test_synthetic_file_passes_validation_with_known_injected_defects():
    orders, _ = generate()
    rep = validate(load_bytes(orders.to_csv(index=False).encode(), "s.csv"))
    codes = {i.code for i in rep.issues}
    assert rep.is_valid and {"PROMISED_BEFORE_ORDER", "DUPLICATES"} <= codes


def test_committed_csv_matches_generator():
    committed = (ROOT / "data" / "synthetic_orders.csv").read_text(encoding="utf-8")
    orders, _ = generate()
    assert orders.to_csv(index=False, lineterminator="\n").strip() == committed.replace("\r\n", "\n").strip()


def test_no_secrets_committed():
    pattern = re.compile(r"(sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|api[_-]?key\s*=\s*['\"][A-Za-z0-9]{16,})")
    skip = {".venv", ".git", ".store", "__pycache__", ".pytest_cache", ".ruff_cache"}
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.parts) & skip) and p.suffix in {".py", ".md", ".toml", ".txt", ".example", ".yml", ".yaml"}:
            assert not pattern.search(p.read_text(encoding="utf-8", errors="ignore")), p


def test_env_example_has_no_real_key():
    env = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "LLM_API_KEY=" in env and not re.search(r"LLM_API_KEY=\S+", env)


def test_gitignore_protects_env_and_store():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gi and ".store" in gi


def test_no_dynamic_code_execution_in_source():
    for p in (ROOT / "src").rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        assert not re.search(r"\b(eval|exec)\(|subprocess|os\.system|__import__\(", txt), p

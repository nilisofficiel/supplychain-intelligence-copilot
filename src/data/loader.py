"""Importation CSV / Excel sécurisée. Les données brutes ne sont jamais modifiées ici."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field

import pandas as pd

from src.config import MAX_FILE_BYTES, MAX_ROWS
from src.data.schema import REQUIRED, detect_columns


class LoadError(Exception):
    """Fichier rejeté (message explicite destiné à l'utilisateur)."""


@dataclass
class LoadResult:
    raw: pd.DataFrame
    mapping: dict[str, str]
    unmapped: list[str]
    missing_required: list[str]
    filename: str
    sha256: str
    warnings: list[str] = field(default_factory=list)


def _detect_sep(text: str) -> str:
    head = text[:4096].splitlines()[:5]
    counts = {s: sum(line.count(s) for line in head) for s in (",", ";", "\t", "|")}
    best = max(counts, key=lambda k: counts[k])
    return best if counts[best] > 0 else ","


def _read_csv(content: bytes) -> pd.DataFrame:
    last_exc: Exception | None = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            sep = _detect_sep(content.decode(enc))
            return pd.read_csv(
                io.BytesIO(content), sep=sep, dtype=str, encoding=enc,
                keep_default_na=False, na_values=[""],
            )
        except UnicodeDecodeError as exc:
            last_exc = exc
        except Exception as exc:  # fichier malformé
            raise LoadError(f"CSV illisible : {exc}") from exc
    raise LoadError(f"Encodage CSV non reconnu : {last_exc}")


def _read_excel(content: bytes) -> pd.DataFrame:
    try:
        return pd.read_excel(io.BytesIO(content), dtype=str, engine="openpyxl")
    except Exception as exc:
        raise LoadError(f"Fichier Excel illisible : {exc}") from exc


def load_bytes(content: bytes, filename: str) -> LoadResult:
    """Charge un fichier importé (taille/format contrôlés). Lève LoadError si non conforme."""
    if not content:
        raise LoadError("Le fichier est vide.")
    if len(content) > MAX_FILE_BYTES:
        raise LoadError(f"Fichier trop volumineux ({len(content) / 1e6:.1f} Mo > {MAX_FILE_BYTES / 1e6:.0f} Mo).")
    name = (filename or "").lower()
    if name.endswith((".xlsx", ".xlsm")):
        if not content.startswith(b"PK"):
            raise LoadError("Le fichier .xlsx est invalide (signature incorrecte).")
        raw = _read_excel(content)
    elif name.endswith((".csv", ".txt")):
        raw = _read_csv(content)
    else:
        raise LoadError("Format non pris en charge : utiliser CSV ou Excel (.xlsx).")

    if raw.shape[1] < 2:
        raise LoadError("Le fichier doit contenir au moins deux colonnes.")
    if len(raw) == 0:
        raise LoadError("Le fichier ne contient aucune ligne de données.")
    if len(raw) > MAX_ROWS:
        raise LoadError(f"Trop de lignes ({len(raw)} > {MAX_ROWS}).")

    raw.columns = [str(c).strip() for c in raw.columns]
    mapping, unmapped = detect_columns(list(raw.columns))
    missing = [c for c in REQUIRED if c not in mapping]
    # supplier_id peut remplacer supplier_name
    if "supplier_name" in missing and "supplier_id" in mapping:
        missing.remove("supplier_name")

    warnings: list[str] = []
    if unmapped:
        warnings.append(f"{len(unmapped)} colonne(s) non reconnue(s) ignorée(s) : {', '.join(unmapped[:8])}")
    return LoadResult(
        raw=raw, mapping=mapping, unmapped=unmapped, missing_required=missing, filename=filename,
        sha256=hashlib.sha256(content).hexdigest()[:16], warnings=warnings,
    )


def load_path(path: str) -> LoadResult:
    with open(path, "rb") as fh:
        content = fh.read()
    return load_bytes(content, path)

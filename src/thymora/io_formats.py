"""Pure-Python bioinformatics file I/O: FASTA, AIRR-seq TSV, CSV mutations, JSON reports.

All parsers operate purely on the Python standard library with optional guarded
Biopython record conversion when ``biopython`` is installed.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

from .types import SomaticMutation, TCRRecord


def is_biopython_available() -> bool:
    """Return True if optional ``biopython`` package is available."""
    return importlib.util.find_spec("Bio") is not None


def to_biopython_seqrecord(seq_id: str, sequence: str, description: str = "") -> Any:
    """Convert a sequence into a ``Bio.SeqRecord.SeqRecord`` when Biopython is installed."""
    if not is_biopython_available():
        raise ImportError("Optional dependency 'biopython' is not installed (pip install thymora[bio])")
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord
    return SeqRecord(Seq(sequence), id=seq_id, description=description)


def write_fasta(records: list[tuple[str, str]], path: str | Path, *, line_width: int = 70) -> Path:
    """Write ``(header, sequence)`` pairs to a wrapped FASTA file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for header, seq in records:
            fh.write(f">{header}\n")
            for i in range(0, len(seq), line_width):
                fh.write(seq[i: i + line_width] + "\n")
    return out_path


def read_fasta(path: str | Path) -> list[tuple[str, str]]:
    """Parse a multi-record FASTA file into ``(header, sequence)`` tuples."""
    in_path = Path(path)
    records: list[tuple[str, str]] = []
    cur_header: str | None = None
    chunks: list[str] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_header is not None:
                    records.append((cur_header, "".join(chunks)))
                cur_header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line.upper())
    if cur_header is not None:
        records.append((cur_header, "".join(chunks)))
    return records


def write_airr_tsv(records: list[TCRRecord], path: str | Path) -> Path:
    """Serialize TCR-beta clonotypes in MiAIRR/AIRR-seq TSV column convention."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sequence_id", "productive", "v_call", "d_call", "j_call",
        "cdr3_nt", "cdr3_aa", "duplicate_count", "frequency", "pgen_nt",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for r in records:
            writer.writerow({
                "sequence_id": r.clonotype_id,
                "productive": "T" if r.productive else "F",
                "v_call": r.v_gene,
                "d_call": r.d_gene,
                "j_call": r.j_gene,
                "cdr3_nt": r.cdr3_nt,
                "cdr3_aa": r.cdr3_aa,
                "duplicate_count": r.count,
                "frequency": f"{r.frequency:.8f}",
                "pgen_nt": f"{r.pgen_nt:.8e}",
            })
    return out_path


def read_airr_tsv(path: str | Path) -> list[TCRRecord]:
    """Read MiAIRR/AIRR-seq TSV rows into ``TCRRecord`` objects."""
    in_path = Path(path)
    out: list[TCRRecord] = []
    with in_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            out.append(
                TCRRecord(
                    clonotype_id=row["sequence_id"],
                    cdr3_nt=row["cdr3_nt"].upper(),
                    cdr3_aa=row["cdr3_aa"].upper(),
                    v_gene=row["v_call"],
                    j_gene=row["j_call"],
                    d_gene=row.get("d_call", "TRBD1*01"),
                    count=int(row.get("duplicate_count", 1)),
                    frequency=float(row.get("frequency", 0.0)),
                    productive=row.get("productive", "T").upper() in ("T", "TRUE", "1"),
                    pgen_nt=float(row.get("pgen_nt", 0.0)),
                )
            )
    return out


def write_mutations_csv(mutations: list[SomaticMutation], path: str | Path) -> Path:
    """Write somatic missense mutations to a structured CSV table."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "mutation_id", "gene", "aa_position", "wt_aa", "mut_aa",
        "wt_protein", "ccf", "tpm", "is_driver", "b2m_loss_fraction",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for m in mutations:
            writer.writerow({
                "mutation_id": m.mutation_id,
                "gene": m.gene,
                "aa_position": m.aa_position,
                "wt_aa": m.wt_aa,
                "mut_aa": m.mut_aa,
                "wt_protein": m.wt_protein,
                "ccf": f"{m.ccf:.6f}",
                "tpm": f"{m.tpm:.4f}",
                "is_driver": "true" if m.is_driver else "false",
                "b2m_loss_fraction": f"{m.b2m_loss_fraction:.6f}",
            })
    return out_path


def read_mutations_csv(path: str | Path) -> list[SomaticMutation]:
    """Read somatic missense mutation records from CSV."""
    in_path = Path(path)
    mutations: list[SomaticMutation] = []
    with in_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            mutations.append(
                SomaticMutation(
                    mutation_id=row["mutation_id"],
                    gene=row["gene"],
                    aa_position=int(row["aa_position"]),
                    wt_aa=row["wt_aa"].upper(),
                    mut_aa=row["mut_aa"].upper(),
                    wt_protein=row["wt_protein"].upper(),
                    ccf=float(row["ccf"]),
                    tpm=float(row["tpm"]),
                    is_driver=row.get("is_driver", "false").lower() in ("true", "1", "yes"),
                    b2m_loss_fraction=float(row.get("b2m_loss_fraction", 0.0)),
                )
            )
    return mutations


def write_json_report(payload: dict[str, Any], path: str | Path) -> Path:
    """Write a deterministic, UTF-8 JSON report file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return out_path


def read_json_report(path: str | Path) -> dict[str, Any]:
    """Load a JSON report dictionary from disk."""
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return data

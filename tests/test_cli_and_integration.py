"""End-to-end integration tests for the full patient pipeline and all 7 CLI subcommands."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from thymora.cli import main as cli_main
from thymora.reporting import run_patient_pipeline
from thymora.viz import assert_ascii_only


def test_end_to_end_patient_pipeline_integration() -> None:
    res = run_patient_pipeline(
        patient_id="TEST-MEL-01",
        n_mutations=10,
        n_clonotypes=25,
        n_epitopes=5,
        seed=42,
        quick=True,
    )
    summary = res["summary"]
    ascii_report = res["ascii_report"]
    assert_ascii_only(ascii_report)
    assert summary["patient_id"] == "TEST-MEL-01"
    assert len(summary["top_neoantigens"]) == 10
    assert len(summary["vaccine_cassette"]["epitope_order"]) == 5
    assert summary["dynamics"]["combo_nadir_tumor"] < summary["dynamics"]["untreated_final_tumor"]


def test_cli_subcommands_via_entry_and_json(tmp_path: Path, capsys) -> None:
    out_demo = tmp_path / "demo.json"
    assert cli_main(["demo", "--seed", "42", "--quick", "--n-mutations", "10", "--n-clones", "20",
                     "--n-epitopes", "4", "--output-json", str(out_demo)]) == 0
    captured = capsys.readouterr()
    assert_ascii_only(captured.out)
    payload = json.loads(out_demo.read_text(encoding="utf-8"))
    assert "vaccine_cassette" in payload

    assert cli_main(["repertoire", "--seed", "42", "--n-clones", "25", "--no-ascii"]) == 0
    assert cli_main([
        "deconvolve", "--seed", "42", "--n-peptides", "60", "--iterations", "20", "--no-ascii",
    ]) == 0
    assert cli_main(["prioritize", "--seed", "42", "--n-mutations", "10", "--no-ascii"]) == 0
    assert cli_main(["vaccine", "--seed", "42", "--n-mutations", "10", "--n-epitopes", "4",
                     "--sa-steps", "30", "--no-ascii"]) == 0
    assert cli_main(["simulate", "--seed", "42", "--days", "50", "--with-sde", "--no-ascii"]) == 0
    assert cli_main(["benchmark", "--seed", "42", "--quick", "--no-ascii"]) == 0


def test_cli_module_subprocess_cp1252_safe() -> None:
    import os
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "cp1252"
    proc = subprocess.run(
        [sys.executable, "-m", "thymora.cli", "simulate", "--days", "40", "--seed", "42"],
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
        env=env,
        check=True,
    )
    assert_ascii_only(proc.stdout)
    assert "Tumor-Immune Dynamics" in proc.stdout

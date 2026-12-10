"""CLI: every command on synthetic inputs (GTDB loading/placement monkeypatched, no external data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

import microflow.api as api
from microflow.agent.wizard import read_design_toml, write_design_toml
from microflow.cli import main as cli
from microflow.concepts.design import AnalysisSpec, ContrastSpec
from tests.fixtures import synthetic_placement, synthetic_profiles
from tests.unit.test_readers import mpa4_text

runner = CliRunner()


def out(res) -> str:
    return " ".join(res.output.split())


@pytest.fixture(autouse=True)
def wide_console(monkeypatch):
    monkeypatch.setattr(cli.console, "width", 250)
    monkeypatch.setattr(cli.err_console, "width", 250)
    monkeypatch.delenv("MICROFLOW_DEBUG", raising=False)


@pytest.fixture
def synth(tmp_path: Path, monkeypatch):
    """Profile + metadata files whose taxa are the tips of the synthetic placement."""
    pl = synthetic_placement()
    ps = synthetic_profiles(pl, n=80)
    prof = pd.DataFrame(ps.X.T, index=ps.features["feature_id"], columns=ps.samples.index)
    prof.index.name = "taxon"
    prof.to_csv(tmp_path / "profiles.tsv", sep="\t")
    meta = ps.samples.copy()
    meta.index.name = "sample_id"
    meta.to_csv(tmp_path / "samples.csv")
    spec = AnalysisSpec(
        contrasts=[
            ContrastSpec(
                name="Disease A",
                variable="disease",
                case_values=["case"],
                control_values=["control"],
                stratum="study",
                covariates=["age"],
            )
        ],
        permutations=99,
        concentration_permutations=99,
        crossfit_splits=2,
    )
    write_design_toml(spec, tmp_path / "design.toml")
    monkeypatch.setattr(api, "load_reference", lambda *a, **k: "synthetic-reference")
    monkeypatch.setattr(api, "place", lambda prof, ref, **k: pl)
    return tmp_path


def analyze(d: Path, *extra: str, cmd: str = "analyze"):
    return runner.invoke(
        cli.app,
        [
            cmd,
            str(d / "profiles.tsv"),
            "--metadata",
            str(d / "samples.csv"),
            "--design",
            str(d / "design.toml"),
            "--out",
            str(d / "runs" / "r1"),
            "--no-report",
            *extra,
        ],
    )


# ------------------------------------------------------------------ simple commands
def test_init_and_version(tmp_path: Path):
    res = runner.invoke(cli.app, ["init", str(tmp_path / "proj")])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "proj" / "input").is_dir() and (tmp_path / "proj" / "runs").is_dir()
    assert "input/" in (tmp_path / "proj" / "README.txt").read_text()
    res = runner.invoke(cli.app, ["version"])
    assert res.exit_code == 0 and "MicroFlow" in res.output


def test_inspect(tmp_path: Path):
    (tmp_path / "s_profile.txt").write_text(mpa4_text(60, 30, 10))
    res = runner.invoke(cli.app, ["inspect", str(tmp_path / "s_profile.txt")])
    assert res.exit_code == 0, res.output
    assert "metaphlan4" in res.output and "SGB" in res.output
    res = runner.invoke(cli.app, ["inspect", str(tmp_path / "s_profile.txt"), "--json"])
    info = json.loads(res.output)
    assert info["format"] == "metaphlan4" and info["n_features"] == 3
    res = runner.invoke(cli.app, ["inspect", str(tmp_path / "missing.tsv")])
    assert res.exit_code == 1 and "How to fix" in out(res)


def test_validate(synth: Path, tmp_path: Path):
    res = runner.invoke(
        cli.app, ["validate", str(synth / "profiles.tsv"), "--metadata", str(synth / "samples.csv")]
    )
    assert res.exit_code == 0, res.output
    bad = pd.DataFrame({"taxon": ["Bacteroides dorei", "Escherichia coli"], "S1": [0.9, 0.9]})
    bad.to_csv(tmp_path / "bad.tsv", sep="\t", index=False)
    res = runner.invoke(cli.app, ["validate", str(tmp_path / "bad.tsv")])
    assert res.exit_code == 1 and "add up to more than 1" in out(res)
    neg = pd.DataFrame({"taxon": ["Bacteroides dorei"], "S1": [-0.5]})
    neg.to_csv(tmp_path / "neg.tsv", sep="\t", index=False)
    res = runner.invoke(cli.app, ["validate", str(tmp_path / "neg.tsv")])
    assert res.exit_code == 1 and "negative" in out(res)


def test_wizard_yes(synth: Path):
    res = runner.invoke(
        cli.app,
        [
            "wizard",
            str(synth / "profiles.tsv"),
            "--metadata",
            str(synth / "samples.csv"),
            "--out",
            str(synth / "wiz.toml"),
            "--yes",
        ],
    )
    assert res.exit_code == 0, res.output
    spec = read_design_toml(synth / "wiz.toml")
    assert spec.contrasts[0].variable in ("disease", "disease2")
    assert spec.contrasts[0].stratum == "study"
    res = runner.invoke(cli.app, ["wizard", str(synth / "profiles.tsv"), "--yes"])
    assert res.exit_code == 1 and "metadata" in out(res)


# ------------------------------------------------------------------ analysis
def test_analyze_and_run_alias(synth: Path):
    res = analyze(synth)
    assert res.exit_code == 0, res.output
    run_dir = synth / "runs" / "r1"
    man = json.loads((run_dir / "manifest.json").read_text())
    assert man["inputs"]["profile"]["sha256"]
    assert man["inputs"]["command"].startswith("microflow analyze")
    assert man["inputs"]["placement_qc"]["placed_mass_fraction"] == pytest.approx(1.0)
    assert (run_dir / "design.toml").exists()
    assert "Placement on the GTDB tree" in res.output and "100.0%" in res.output
    again = analyze(synth)
    assert again.exit_code == 1 and "already contains" in out(again)
    alias = analyze(synth, "--overwrite", "--permutations", "199", cmd="run")
    assert alias.exit_code == 0, alias.output
    assert json.loads((run_dir / "manifest.json").read_text())["spec"]["permutations"] == 199


def test_analyze_with_report_never_fails_after_saving(synth: Path):
    res = runner.invoke(
        cli.app,
        [
            "analyze",
            str(synth / "profiles.tsv"),
            "--metadata",
            str(synth / "samples.csv"),
            "--design",
            str(synth / "design.toml"),
            "--out",
            str(synth / "runs" / "rep"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (synth / "runs" / "rep" / "manifest.json").exists()
    assert "Report:" in res.output or "report" in res.output.lower()


def test_analyze_design_mismatch_is_explained(synth: Path):
    spec = AnalysisSpec(
        contrasts=[
            ContrastSpec(
                name="x",
                variable="diseas",
                case_values=["case"],
                control_values=["Control"],
                stratum="study",
            )
        ],
        permutations=99,
    )
    write_design_toml(spec, synth / "design.toml")
    res = analyze(synth)
    assert res.exit_code == 1
    text = out(res)
    assert "does not match the metadata" in text and "did you mean 'disease'" in text
    assert "Traceback" not in res.output


def test_debug_flag_shows_exception(synth: Path):
    res = runner.invoke(cli.app, ["--debug", "inspect", str(synth / "nope.tsv"), "--json"])
    assert res.exit_code == 1  # inspect reports unreadable files itself
    res = runner.invoke(cli.app, ["--debug", "report", str(synth / "nope")])
    assert res.exception is not None and not isinstance(res.exception, SystemExit)
    res = runner.invoke(cli.app, ["report", str(synth / "nope")])
    assert res.exit_code == 1 and "How to fix" in out(res)


def test_reproduce_and_explain(synth: Path):
    assert analyze(synth).exit_code == 0
    run_dir = synth / "runs" / "r1"
    res = runner.invoke(cli.app, ["reproduce", str(run_dir)])
    assert res.exit_code == 0, res.output
    text = out(res)
    assert "microflow analyze" in text and "unchanged" in text and "--execute" in text
    res = runner.invoke(
        cli.app, ["reproduce", str(run_dir), "--execute", "--out", str(synth / "runs" / "again")]
    )
    assert res.exit_code == 0, res.output
    assert "identical" in out(res)
    res = runner.invoke(cli.app, ["explain", str(run_dir)])
    assert res.exit_code == 0, res.output
    assert "Disease A" in res.output
    res = runner.invoke(cli.app, ["explain", str(run_dir), "--contrast", "nope"])
    assert res.exit_code == 1 and "Available: Disease A" in out(res)


def test_map_and_bundle(synth: Path):
    res = runner.invoke(
        cli.app, ["map", str(synth / "profiles.tsv"), "--out", str(synth / "placement.parquet")]
    )
    assert res.exit_code == 0, res.output
    tab = pd.read_parquet(synth / "placement.parquet")
    assert {"feature_id", "tip", "method", "mean_abundance"} <= set(tab.columns)
    res = runner.invoke(
        cli.app,
        [
            "bundle",
            str(synth / "profiles.tsv"),
            "--metadata",
            str(synth / "samples.csv"),
            "--out",
            str(synth / "bundle"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (synth / "bundle" / "abundance.parquet").exists()
    res = runner.invoke(cli.app, ["inspect", str(synth / "bundle")])
    assert res.exit_code == 0 and "bundle" in res.output


# ------------------------------------------------------------------ optional parts
def test_serve_without_mcp(monkeypatch):
    monkeypatch.setitem(sys.modules, "microflow.agent.server", None)
    res = runner.invoke(cli.app, ["serve"])
    assert res.exit_code == 1 and "pip install 'microflow[mcp]'" in out(res)


def test_atlas_commands(synth: Path, monkeypatch):
    monkeypatch.setitem(sys.modules, "microflow.atlas.project", None)
    res = runner.invoke(cli.app, ["atlas", "compare", str(synth), "--atlas", str(synth)])
    assert res.exit_code == 1 and "not available" in out(res)
    monkeypatch.delitem(sys.modules, "microflow.atlas.project")
    import microflow.atlas.build as build
    import microflow.atlas.project as project

    calls = {}
    monkeypatch.setattr(
        project,
        "compare_run",
        lambda run_dir, atlas_dir, ref=None: pd.DataFrame(
            {"contrast": ["Disease A"], "atlas_contrast": ["CRC (atlas)"], "cosine": [0.42]}
        ),
    )

    def fake_build(run_dir, out_dir, *, samples=None, overwrite=False):
        calls["build"] = (run_dir, out_dir, overwrite)
        return Path(out_dir)

    monkeypatch.setattr(build, "build_atlas", fake_build)
    res = runner.invoke(
        cli.app,
        ["atlas", "compare", str(synth), "--atlas", str(synth), "--out", str(synth / "cmp.tsv")],
    )
    assert res.exit_code == 0, res.output
    assert "CRC (atlas)" in res.output and (synth / "cmp.tsv").exists()
    res = runner.invoke(
        cli.app,
        [
            "atlas",
            "build",
            str(synth),
            "--out",
            str(synth / "atlas"),
            "--overwrite",
            "--license",
            "ODbL-1.0",
        ],
    )
    assert res.exit_code == 0, res.output
    assert calls["build"][2] is True  # unsupported --license is dropped for this signature


def test_setup_downloads_into_layout(tmp_path, monkeypatch):
    from microflow.utils import download

    def fake_open(url, dest):
        dest.write_text("x")

    out = download.fetch(
        download.reference_files(ncbi=True), tmp_path, progress=lambda m: None, opener=fake_open
    )
    assert (tmp_path / "raw/gtdb/release226/bac120_r226.tree").exists()
    assert (
        tmp_path
        / "raw/MetaPhlAn-master/metaphlan/utils/mpa_vJan26_CHOCOPhlAnSGB_202611_SGB2GTDB_r226.tsv"
    ).exists()
    assert all(v["status"] == "downloaded" for v in out.values())
    again = download.fetch(
        download.reference_files(), tmp_path, progress=lambda m: None, opener=fake_open
    )
    assert all(v["status"] == "present" for v in again.values())  # never overwrites


def test_fetch_atlas_verifies_checksum_and_unpacks(tmp_path):
    import hashlib
    import io
    import tarfile

    from microflow.utils import download as dl

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = b'{"contrasts": {}}'
        ti = tarfile.TarInfo(f"{dl.ATLAS_NAME}/MANIFEST.json")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    blob = buf.getvalue()

    def opener(url, dest):
        Path(dest).write_bytes(blob)

    good = hashlib.sha256(blob).hexdigest()
    with pytest.raises(RuntimeError, match="checksum"):
        dl.fetch_atlas(tmp_path, sha256="0" * 64, opener=opener, progress=lambda m: None)
    out = dl.fetch_atlas(tmp_path, sha256=good, opener=opener, progress=lambda m: None)
    assert (out / "MANIFEST.json").exists()

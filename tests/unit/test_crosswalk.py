"""NCBI -> GTDB crosswalk on a tiny synthetic GTDB metadata table (+ one test on real data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microflow.taxonomy.ncbi_crosswalk import (
    NCBICrosswalk,
    genus_from_name,
    name_variants,
    normalize_name,
    normalize_taxid,
)

FAM = "d__Bacteria;p__Bacillota;c__Clostridia;o__Oscillospirales;f__Ruminococcaceae"
LACH = "d__Bacteria;p__Bacillota;c__Clostridia;o__Lachnospirales;f__Lachnospiraceae"
BACT = "d__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;f__Bacteroidaceae"


def g(lineage_prefix: str, genus: str, species: str) -> str:
    return f"{lineage_prefix};g__{genus};s__{species}"


def ncbi(genus: str, species: str) -> str:
    return f"d__Bacteria;p__Bacillota;c__Clostridia;o__Eubacteriales;f__X;g__{genus};s__{species}"


def genomes() -> pd.DataFrame:
    rows = []

    def add(n, gtdb, sp_taxid, ncbi_tax, strain_taxid="", unfiltered=""):
        for _ in range(n):
            rows.append(
                {
                    "accession": f"G{len(rows)}",
                    "gtdb_taxonomy": gtdb,
                    "ncbi_species_taxid": sp_taxid,
                    "ncbi_taxid": strain_taxid,
                    "ncbi_taxonomy": ncbi_tax,
                    "ncbi_taxonomy_unfiltered": unfiltered,
                }
            )

    fp = ncbi("Faecalibacterium", "Faecalibacterium prausnitzii")
    # majority: 8 of 10 genomes in one GTDB species
    add(
        8,
        g(FAM, "Faecalibacterium", "Faecalibacterium prausnitzii"),
        "853",
        fp,
        strain_taxid="411483",
    )
    add(2, g(FAM, "Faecalibacterium", "Faecalibacterium duncaniae"), "853", fp)
    # split vote: 4/3/3 among species of one genus -> genus (consensus >= 90 %)
    rt = ncbi("Mediterraneibacter", "[Ruminococcus] torques")
    add(4, g(LACH, "Mediterraneibacter", "Mediterraneibacter torques"), "33039", rt)
    add(3, g(LACH, "Mediterraneibacter", "Mediterraneibacter sp1"), "33039", rt)
    add(3, g(LACH, "Mediterraneibacter", "Mediterraneibacter sp2"), "33039", rt)
    # split with outlier: 4/3/2 in three genera of one family + 1 in another phylum
    # (top species 40 % < 50 %; family holds 9/10 = 90 %) -> family
    mx = ncbi("Mixedia", "Mixedia mixta")
    add(4, g(LACH, "Blautia", "Blautia a"), "999", mx)
    add(3, g(LACH, "Dorea", "Dorea b"), "999", mx)
    add(2, g(LACH, "Roseburia", "Roseburia e"), "999", mx)
    add(1, g(BACT, "Bacteroides", "Bacteroides c"), "999", mx)
    # domain-only consensus -> unmapped
    sc = ncbi("Scattera", "Scattera sp. CAG:1")
    add(1, g(LACH, "Blautia", "Blautia a"), "777", sc)
    add(1, g(BACT, "Bacteroides", "Bacteroides c"), "777", sc)
    add(
        1,
        g(
            "d__Bacteria;p__Actinomycetota;c__Actinomycetes;o__Bifidobacteriales;f__Bifidobacteriaceae",
            "Bifidobacterium",
            "Bifidobacterium d",
        ),
        "777",
        sc,
    )
    # filtered taxonomy has no species; unfiltered keeps the 'sp.' name
    add(
        2,
        g(BACT, "Phocaeicola", "Phocaeicola sp000"),
        "555",
        "d__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;f__Bacteroidaceae;g__Phocaeicola;s__",
        unfiltered="d__Bacteria;x__FCB group;p__Bacteroidota;g__Phocaeicola;s__Phocaeicola sp. CAG:144",
    )
    # genus vote: other Faecalibacterium species
    add(
        3,
        g(FAM, "Faecalibacterium", "Faecalibacterium longum"),
        "1500",
        ncbi("Faecalibacterium", "Faecalibacterium longum"),
    )
    return pd.DataFrame(rows)


@pytest.fixture
def cw() -> NCBICrosswalk:
    return NCBICrosswalk.from_genomes(genomes(), "r226")


def annotate(cw, **cols) -> pd.DataFrame:
    n = len(next(iter(cols.values())))
    feats = pd.DataFrame({"feature_id": [f"f{i}" for i in range(n)], **cols})
    return cw.annotate(feats).set_index("feature_id")


def test_name_helpers():
    assert normalize_name("[Ruminococcus]_torques") == normalize_name("ruminococcus torques")
    assert normalize_name("Bacteroides sp. CAG:144") == normalize_name("Bacteroides_sp_CAG_144")
    assert (
        normalize_name("Candidatus Methanomassiliicoccus intestinalis")
        == "methanomassiliicoccus intestinalis"
    )
    assert normalize_name("nan") == "" and normalize_name(None) == ""
    assert "bifidobacterium longum" in name_variants("Bifidobacterium longum subsp. infantis")
    assert "adlercreutzia equolifaciens" in name_variants("Adlercreutzia equolifaciens_1")
    assert genus_from_name("[Eubacterium] rectale") == ""
    assert genus_from_name("Candidatus Stoquefichus sp. KLE1796") == "Candidatus Stoquefichus"
    assert genus_from_name("uncultured Blautia sp.") == ""
    assert genus_from_name("Bacteroides_dorei") == "Bacteroides"
    assert (
        normalize_taxid(853.0) == "853"
        and normalize_taxid("-1") == ""
        and normalize_taxid("NA") == ""
    )


def test_taxid_majority_vote(cw):
    a = annotate(cw, ncbi_taxid=["853", "411483"])
    assert a.loc["f0", "method"] == "ncbi_taxid_vote"
    assert a.loc["f0", "gtdb_lineage"].endswith("s__Faecalibacterium prausnitzii")
    assert a.loc["f0", "vote_share"] == pytest.approx(0.8)
    assert a.loc["f0", "n_genomes"] == 10
    assert a.loc["f1", "method"] == "ncbi_taxid_vote"  # strain taxid fallback


def test_split_vote_returns_deepest_consensus(cw):
    a = annotate(cw, ncbi_taxid=["33039", "999", "777"])
    assert a.loc["f0", "gtdb_lineage"] == f"{LACH};g__Mediterraneibacter;s__"
    assert a.loc["f0", "vote_share"] == pytest.approx(1.0)
    assert a.loc["f1", "gtdb_lineage"] == f"{LACH};g__;s__"
    assert a.loc["f1", "vote_share"] == pytest.approx(0.9)
    assert a.loc["f2", "method"] == "unmapped" and a.loc["f2", "gtdb_lineage"] == ""


def test_name_and_genus_fallbacks(cw):
    a = annotate(
        cw,
        ncbi_taxid=["", "", "", "", "", ""],
        ncbi_name=[
            "Faecalibacterium prausnitzii",
            "[Ruminococcus] torques",
            "Ruminococcus_torques",
            "Phocaeicola sp. CAG:144",
            "Faecalibacterium newspecies",
            "Nonexistia nulla",
        ],
        ncbi_genus=["", "", "", "", "", ""],
    )
    assert a.loc["f0", "method"] == "ncbi_name_vote"
    assert (
        a.loc["f1", "method"] == "ncbi_name_vote"
        and "Mediterraneibacter" in a.loc["f1", "gtdb_lineage"]
    )
    assert a.loc["f2", "method"] == "ncbi_name_vote"  # MetaPhlAn-style name, no brackets
    assert a.loc["f3", "gtdb_lineage"].endswith(
        "s__Phocaeicola sp000"
    )  # from the unfiltered taxonomy
    assert a.loc["f4", "method"] == "ncbi_genus_vote"
    assert a.loc["f4", "gtdb_lineage"] == f"{FAM};g__Faecalibacterium;s__"
    assert a.loc["f5", "method"] == "unmapped"


def test_taxid_miss_falls_back_to_name_and_feature_id(cw):
    a = annotate(cw, ncbi_taxid=["123456"], ncbi_name=["Faecalibacterium prausnitzii"])
    assert a.loc["f0", "method"] == "ncbi_name_vote"
    b = cw.annotate(pd.DataFrame({"feature_id": ["species:Faecalibacterium prausnitzii"]}))
    assert b["method"].iloc[0] == "ncbi_name_vote"


def test_load_from_file_with_cache(tmp_path: Path):
    meta = genomes()
    meta["checkm2_completeness"] = 99.0  # extra columns are ignored
    path = tmp_path / "bac120_metadata_r226.tsv.gz"
    meta.to_csv(path, sep="\t", index=False, compression="gzip")
    cache = tmp_path / "cache"
    cw1 = NCBICrosswalk.load("226", metadata_paths=[path], cache_dir=cache)
    files = list(cache.glob("ncbi_crosswalk_r226_*.parquet"))
    assert len(files) == 1
    cw2 = NCBICrosswalk.load(None, metadata_paths=[path], cache_dir=cache)
    assert cw2.release == "r226"
    a1 = annotate(cw1, ncbi_taxid=["853", "33039"])
    a2 = annotate(cw2, ncbi_taxid=["853", "33039"])
    pd.testing.assert_frame_equal(a1, a2)
    bad = tmp_path / "x.tsv"
    pd.DataFrame({"a": [1]}).to_csv(bad, sep="\t", index=False)
    with pytest.raises(ValueError, match="not a GTDB metadata file"):
        NCBICrosswalk.load("226", metadata_paths=[bad], cache_dir="")


def test_missing_default_metadata_is_explained(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MICROFLOW_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="bac120_metadata_r226"):
        NCBICrosswalk.load("226")


@pytest.mark.data
def test_cmd_crc_placed_mass_on_gtdb_r226():
    from microflow import api
    from microflow.io.readers import read_any

    root = Path("microflow_data/raw/cmd_crc")
    meta = Path("microflow_data/raw/gtdb/release226/bac120_metadata_r226.tsv.gz")
    if not (root / "cmd_crc_counts_species.tsv").exists() or not meta.exists():
        pytest.skip("cmd_crc example or GTDB r226 metadata not available")
    prof = read_any(root / "cmd_crc_counts_species.tsv", root / "cmd_crc_metadata.csv")
    ref = api.load_reference()
    placement = api.place(prof, ref)
    Xt = placement.aggregate(prof.X, prof.features["feature_id"])
    placed = Xt.sum() / prof.X.sum()
    assert placed >= 0.85, placed
    per_sample = Xt.sum(1) / prof.X.sum(1)
    assert np.median(per_sample) >= 0.85

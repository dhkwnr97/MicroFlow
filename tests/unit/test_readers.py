"""Readers: every supported format, metadata matching, scaling, bundles, inspect."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microflow.io.bundle import read_bundle, write_bundle
from microflow.io.detect import inspect_file
from microflow.io.readers import ProfileReadError, read_any

MPA4_HEAD = (
    "#mpa_vJan26_CHOCOPhlAnSGB_202611\n#/usr/bin/metaphlan --input_type bowtie2out\n"
    "#12345 reads processed\n#SampleID\tMetaphlan_Analysis\n"
    "#clade_name\tNCBI_tax_id\trelative_abundance\tadditional_species\n"
)
BAC = "k__Bacteria|p__Bacillota|c__Clostridia|o__Eubacteriales|f__Oscillospiraceae|g__Faecalibacterium"
BACT = (
    "k__Bacteria|p__Bacteroidota|c__Bacteroidia|o__Bacteroidales|f__Bacteroidaceae|g__Bacteroides"
)
EUK = "k__Eukaryota|p__Eukaryota_unclassified|c__Blastocystea|o__Blastocystida|f__Blastocystidae|g__Blastocystis"


def mpa4_text(fp: float, bd: float, unc: float, euk: float = 0.0) -> str:
    """A MetaPhlAn 4 single-sample profile with all ranks (percent)."""
    cl = 100.0 - unc
    rows = [("UNCLASSIFIED", "-1", unc)]
    bac = cl - euk
    rows += [("k__Bacteria", "2", bac)]
    if euk:
        rows += [("k__Eukaryota", "2759", euk)]
    rows += [
        ("k__Bacteria|p__Bacillota", "2|1239", fp),
        (BAC, "2|1239|186801|186802|216572|216851", fp),
        (f"{BAC}|s__Faecalibacterium_prausnitzii", "2|1239|186801|186802|216572|216851|853", fp),
        (
            f"{BAC}|s__Faecalibacterium_prausnitzii|t__SGB15316",
            "2|1239|186801|186802|216572|216851|853|",
            fp,
        ),
        ("k__Bacteria|p__Bacteroidota", "2|976", bd),
        (BACT, "2|976|200643|171549|815|816", bd),
        (f"{BACT}|s__GGB1234_SGB4121", "2|976|200643|171549|815|816|", bd / 2),
        (f"{BACT}|s__GGB1234_SGB4121|t__SGB4121", "2|976|200643|171549|815|816||", bd / 2),
        (f"{BACT}|s__Bacteroides_dorei", "2|976|200643|171549|815|816|357276", bd / 2),
        (
            f"{BACT}|s__Bacteroides_dorei|t__SGB1814_group",
            "2|976|200643|171549|815|816|357276|",
            bd / 2,
        ),
    ]
    if euk:
        rows += [
            (EUK, "2759||||||", euk),
            (f"{EUK}|s__Blastocystis_sp_subtype_1", "2759|||||||", euk),
            (f"{EUK}|s__Blastocystis_sp_subtype_1|t__EGB0001", "2759||||||||", euk),
        ]
    return MPA4_HEAD + "".join(f"{a}\t{b}\t{c:.5f}\t\n" for a, b, c in rows)


@pytest.fixture
def mpa4_dir(tmp_path: Path) -> Path:
    d = tmp_path / "mpa"
    d.mkdir()
    (d / "S1_profile.txt").write_text(mpa4_text(60.0, 30.0, 10.0))
    (d / "S2_profile.txt").write_text(mpa4_text(20.0, 55.0, 20.0, euk=5.0))
    return d


# ------------------------------------------------------------------ MetaPhlAn 4
def test_metaphlan4_directory(mpa4_dir: Path):
    p = read_any(mpa4_dir)
    assert p.source["format"] == "metaphlan4"
    assert p.source["database"] == "mpa_vJan26_CHOCOPhlAnSGB_202611"
    assert p.source["leaf_rank"] == "SGB"
    assert list(p.samples.index) == ["S1", "S2"]
    fids = list(p.features["feature_id"])
    assert set(fids) == {"t__SGB15316", "t__SGB4121", "t__SGB1814_group"}
    # leaves only: no double counting; rows sum to classified bacterial share
    np.testing.assert_allclose(p.X.sum(1), [0.90, 0.75], atol=1e-9)
    np.testing.assert_allclose(p.samples["unclassified_fraction"], [0.10, 0.20])
    np.testing.assert_allclose(p.samples["eukaryote_fraction"], [0.0, 0.05])
    assert p.source["eukaryote_features"] and "t__EGB0001" in p.source["eukaryote_features"][0]
    assert p.source["dropped"]["eukaryote_or_virus_rows"] == 1
    assert p.source["dropped"]["higher_rank_rows"] > 0
    f = p.features.set_index("feature_id")
    assert f.loc["t__SGB15316", "ncbi_name"] == "Faecalibacterium prausnitzii"
    assert f.loc["t__SGB15316", "ncbi_taxid"] == "853"
    assert f.loc["t__SGB4121", "ncbi_name"] == ""  # unnamed GGB/SGB species
    assert f.loc["t__SGB1814_group", "sgb"] == "SGB1814_group"


def test_metaphlan4_glob_and_single(mpa4_dir: Path):
    p = read_any(str(mpa4_dir / "S*_profile.txt"))
    assert p.X.shape == (2, 3)
    one = read_any(mpa4_dir / "S1_profile.txt")
    assert one.source["layout"] == "single" and list(one.samples.index) == ["S1"]


def test_metaphlan4_merged(tmp_path: Path):
    s1 = pd.read_csv(
        pd.io.common.StringIO(mpa4_text(60, 30, 10)), sep="\t", comment="#", header=None
    )
    s2 = pd.read_csv(
        pd.io.common.StringIO(mpa4_text(20, 70, 10)), sep="\t", comment="#", header=None
    )
    merged = pd.DataFrame(
        {"clade_name": s1[0], "clade_taxid": s1[1], "A_profile": s1[2], "B_profile": s2[2]}
    )
    path = tmp_path / "merged.tsv"
    path.write_text("#mpa_vJun23_CHOCOPhlAnSGB_202307\n" + merged.to_csv(sep="\t", index=False))
    p = read_any(path)
    assert p.source["format"] == "metaphlan4"
    assert list(p.samples.index) == ["A", "B"]
    assert p.X.shape == (2, 3)
    np.testing.assert_allclose(p.X.sum(1), [0.9, 0.9])


def test_metaphlan3_single_species_rows(tmp_path: Path):
    txt = (
        "#mpa_v30_CHOCOPhlAn_201901\n#clade_name\tNCBI_tax_id\trelative_abundance\tadditional_species\n"
        f"k__Bacteria\t2\t100.0\t\n{BACT}\t2|976|200643|171549|815|816\t100.0\t\n"
        f"{BACT}|s__Bacteroides_dorei\t2|976|200643|171549|815|816|357276\t60.0\t\n"
        f"{BACT}|s__Bacteroides_sp_CAG_144\t2|976|200643|171549|815|816|1262738\t40.0\t\n"
    )
    path = tmp_path / "x_profile.tsv"
    path.write_text(txt)
    p = read_any(path)
    assert p.source["format"] == "metaphlan3"
    assert p.source["leaf_rank"] == "species"
    f = p.features.set_index("feature_id")
    assert f.loc["s__Bacteroides_dorei", "ncbi_name"] == "Bacteroides dorei"
    assert f.loc["s__Bacteroides_dorei", "ncbi_taxid"] == "357276"
    assert f.loc["s__Bacteroides_dorei", "ncbi_genus"] == "Bacteroides"
    np.testing.assert_allclose(p.X, [[0.6, 0.4]])


def test_cmd_lineage_table_both_orientations(tmp_path: Path):
    rows = [
        f"{BACT}|s__Bacteroides_dorei",
        f"{BAC}|s__Faecalibacterium_prausnitzii",
        f"{EUK}|s__Blastocystis_hominis",
    ]
    df = pd.DataFrame({"S1": [50.0, 45.0, 5.0], "S2": [10.0, 90.0, 0.0]}, index=rows)
    df.to_csv(tmp_path / "cmd.tsv", sep="\t")
    p = read_any(tmp_path / "cmd.tsv")
    assert p.source["format"] == "metaphlan3"
    assert p.X.shape == (2, 2)
    np.testing.assert_allclose(p.X.sum(1), [0.95, 1.0])
    df.T.to_csv(tmp_path / "cmd_t.csv")
    q = read_any(tmp_path / "cmd_t.csv")
    assert q.source["orientation"] == "samples_x_features"
    np.testing.assert_allclose(np.sort(q.X, axis=1), np.sort(p.X, axis=1))


def test_cmd_short_names_counts(tmp_path: Path):
    df = pd.DataFrame(
        {
            "feature_id": [
                "species:Faecalibacterium prausnitzii",
                "species:[Eubacterium] rectale",
                "genus:Streptococcus",
                "species:Adlercreutzia equolifaciens_1",
            ],
            "SID1": [500, 300, 200, 0],
            "SID2": [0, 10, 0, 30],
        }
    )
    df.to_csv(tmp_path / "counts.tsv", sep="\t", index=False)
    meta = pd.DataFrame(
        {"sample_id": ["SID1", "SID2", "SID3"], "disease": ["CRC", "control", "control"]}
    )
    meta.to_csv(tmp_path / "meta.csv", index=False)
    p = read_any(tmp_path / "counts.tsv", tmp_path / "meta.csv")
    assert p.source["format"] == "cmd"
    assert p.source["value_scale"] == "counts"
    np.testing.assert_allclose(p.X.sum(1), 1.0)
    np.testing.assert_allclose(p.X[0], [0.5, 0.3, 0.2, 0.0])
    f = p.features.set_index("feature_id")
    assert f.loc["species:[Eubacterium] rectale", "ncbi_name"] == "[Eubacterium] rectale"
    assert (
        f.loc["species:[Eubacterium] rectale", "ncbi_genus"] == ""
    )  # bracketed genus is not trusted
    assert f.loc["genus:Streptococcus", "ncbi_genus"] == "Streptococcus"
    assert list(p.samples["disease"]) == ["CRC", "control"]
    assert any("no profile" in w for w in p.source["warnings"])  # SID3 only in metadata


def test_motus(tmp_path: Path):
    txt = (
        "# git tag version 3.0.3 |  motus version 3.0.3 | map_tax 3.0.3\n# call: motus profile -p\n"
        "#consensus_taxonomy\tNCBI_tax_id\tsampleA\n"
        "Bacteroides vulgatus [ref_mOTU_v3_00001]\t821\t0.5\n"
        "Faecalibacterium prausnitzii [ref_mOTU_v3_00002]\t853\t0.3\n"
        "Clostridiales species incertae sedis [meta_mOTU_v3_12345]\tNA\t0.1\n"
        "unassigned\tNA\t0.1\n"
    )
    (tmp_path / "a.motus").write_text(txt)
    p = read_any(tmp_path / "a.motus")
    assert p.source["format"] == "motus" and p.source["profiler"] == "mOTUs 3.0.3"
    assert list(p.samples.index) == ["sampleA"]
    f = p.features.set_index("feature_id")
    assert f.loc["ref_mOTU_v3_00001", "ncbi_name"] == "Bacteroides vulgatus"
    assert f.loc["ref_mOTU_v3_00001", "ncbi_taxid"] == "821"
    np.testing.assert_allclose(p.samples["unclassified_fraction"], [0.1])
    np.testing.assert_allclose(p.X.sum(), 0.9)


def test_gmrepo(tmp_path: Path):
    df = pd.DataFrame(
        {
            "accession_id": ["R1"] * 4 + ["R2"] * 3,
            "ncbi_taxon_id": [853, 357276, -1, 816, 853, -1, 816],
            "taxon_rank_level": [
                "species",
                "species",
                "species",
                "genus",
                "species",
                "species",
                "genus",
            ],
            "relative_abundance": [60.0, 30.0, 10.0, 30.0, 80.0, 20.0, 0.0],
            "scientific_name": [
                "Faecalibacterium prausnitzii",
                "Phocaeicola dorei",
                "unclassified",
                "Bacteroides",
                "Faecalibacterium prausnitzii",
                "unclassified",
                "Bacteroides",
            ],
        }
    )
    df.to_csv(tmp_path / "gm.tsv", sep="\t", index=False)
    p = read_any(tmp_path / "gm.tsv")
    assert p.source["format"] == "gmrepo"
    assert set(p.features["feature_id"]) == {"853", "357276"}
    assert p.source["dropped"]["higher_rank_rows"] == 2
    np.testing.assert_allclose(p.samples["unclassified_fraction"], [0.1, 0.2])
    np.testing.assert_allclose(p.X.sum(1), [0.9, 0.8])
    assert (
        p.features.set_index("feature_id").loc["853", "ncbi_name"] == "Faecalibacterium prausnitzii"
    )


def test_long_table_all_ranks_uses_sgb_leaves(tmp_path: Path):
    s1 = pd.read_csv(
        pd.io.common.StringIO(mpa4_text(60, 30, 10)), sep="\t", comment="#", header=None
    )
    long = pd.concat(
        [
            pd.DataFrame({"sample_alias": sid, "clade_name": s1[0], "rel_abund": s1[2]})
            for sid in ("a", "b")
        ]
    )
    long.to_csv(tmp_path / "long.tsv.gz", sep="\t", index=False, compression="gzip")
    p = read_any(tmp_path / "long.tsv.gz")
    assert p.source["format"] == "long" and p.source["leaf_rank"] == "SGB"
    np.testing.assert_allclose(p.X.sum(1), [0.9, 0.9])


def test_gtdb_wide_samples_by_features_and_xlsx(tmp_path: Path):
    lin_a = (
        "d__Bacteria;p__Bacillota;c__Clostridia;o__Oscillospirales;f__Ruminococcaceae;g__Faecalibacterium;"
        "s__Faecalibacterium prausnitzii"
    )
    lin_b = (
        "d__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;f__Bacteroidaceae;g__Phocaeicola;"
        "s__Phocaeicola dorei"
    )
    df = pd.DataFrame({"sample": ["x", "y"], lin_a: [0.7, 0.2], lin_b: [0.3, 0.8]})
    df.to_csv(tmp_path / "g.csv", index=False)
    p = read_any(tmp_path / "g.csv")
    assert p.source["feature_naming"] == "gtdb"
    assert set(p.features["gtdb_lineage"]) == {lin_a, lin_b}
    assert p.source["value_scale"] == "fraction"
    df.to_excel(tmp_path / "g.xlsx", index=False)
    q = read_any(tmp_path / "g.xlsx")
    np.testing.assert_allclose(q.X, p.X)


def test_plain_names_orientation_from_metadata(tmp_path: Path):
    # sample ids that look like nothing special: orientation decided by metadata ids
    df = pd.DataFrame(
        {
            "id": ["P1", "P2", "P3"],
            "Bacteroides dorei": [10, 20, 30],
            "Escherichia coli": [90, 80, 70],
        }
    )
    df.to_csv(tmp_path / "t.tsv", sep="\t", index=False)
    meta = pd.DataFrame({"subject": ["P1", "P2", "P3"], "group": ["a", "b", "a"]})
    meta.to_csv(tmp_path / "m.tsv", sep="\t", index=False)
    p = read_any(tmp_path / "t.tsv", tmp_path / "m.tsv")
    assert p.source["orientation"] == "samples_x_features"
    assert p.source["metadata"]["sample_column"] == "subject"
    assert p.source["value_scale"] == "percent"
    np.testing.assert_allclose(p.X.sum(1), 1.0)
    assert list(p.features["ncbi_name"]) == ["Bacteroides dorei", "Escherichia coli"]


def test_metadata_matching_rules(tmp_path: Path, mpa4_dir: Path):
    meta = pd.DataFrame(
        {"Run": ["s1", "S2_metaphlan", "S9"], "x": [1, 2, 3]}
    )  # case / suffix differences
    meta.to_csv(tmp_path / "m.csv", index=False)
    p = read_any(mpa4_dir, tmp_path / "m.csv")
    assert list(p.samples.index) == ["s1", "S2_metaphlan"]
    assert p.source["metadata"]["id_matching"] == "normalised"
    assert list(p.samples["x"]) == [1, 2]
    meta2 = pd.DataFrame({"sid": ["S1"], "x": [1]})
    meta2.to_csv(tmp_path / "m2.csv", index=False)
    q = read_any(mpa4_dir, tmp_path / "m2.csv", sample_column="sid")
    assert q.source["metadata"]["n_missing_metadata"] == 1
    assert np.isnan(q.samples.loc["S2", "x"])
    assert any("no row in the metadata" in w for w in q.source["warnings"])
    with pytest.raises(ProfileReadError, match="no column named"):
        read_any(mpa4_dir, tmp_path / "m2.csv", sample_column="nope")
    pd.DataFrame({"a": ["zz"], "b": [1]}).to_csv(tmp_path / "m3.csv", index=False)
    with pytest.raises(ProfileReadError, match="None of the 2 sample names"):
        read_any(mpa4_dir, tmp_path / "m3.csv")


def test_read_errors(tmp_path: Path):
    with pytest.raises(ProfileReadError, match="not found"):
        read_any(tmp_path / "missing.tsv")
    pd.DataFrame({"taxon": ["Bacteroides dorei", "Escherichia coli"], "S1": [-1.2, 0.5]}).to_csv(
        tmp_path / "clr.tsv", sep="\t", index=False
    )
    with pytest.raises(ProfileReadError, match="negative") as ei:
        read_any(tmp_path / "clr.tsv")
    assert "CLR" in ei.value.suggestion
    with pytest.raises(ProfileReadError):
        read_any(tmp_path / "clr.tsv", fmt="nonsense")


def test_gz_and_missing_cells(tmp_path: Path):
    txt = (
        "taxon\tS1\tS2\nBacteroides dorei\t0.5\t\nEscherichia coli\t0.5\tNA\nBlautia obeum\t0\t1\n"
    )
    with gzip.open(tmp_path / "t.tsv.gz", "wt") as fh:
        fh.write(txt)
    p = read_any(tmp_path / "t.tsv.gz")
    assert p.source["filled_missing_values"] == 2
    np.testing.assert_allclose(p.X, [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])


# ------------------------------------------------------------------ bundle + inspect
def test_bundle_roundtrip(tmp_path: Path, mpa4_dir: Path):
    meta = pd.DataFrame({"sample": ["S1", "S2"], "disease": ["CRC", "control"], "age": [60, 70]})
    meta.to_csv(tmp_path / "m.csv", index=False)
    p = read_any(mpa4_dir, tmp_path / "m.csv")
    out = write_bundle(p, tmp_path / "bundle", source_files=[mpa4_dir, tmp_path / "m.csv"])
    man = (out / "manifest.json").read_text()
    assert "sha256" in man and "mpa_vJan26" in man
    long = pd.read_parquet(out / "abundance.parquet")
    assert list(long.columns) == ["sample_id", "feature_id", "value"]
    assert (long["value"] > 0).all() and long["value"].dtype == np.float64
    assert (out / "samples.tsv").read_text().startswith("sample_id\t")
    q = read_bundle(out)
    np.testing.assert_array_equal(q.X, p.X)
    assert list(q.samples.index) == ["S1", "S2"]
    assert list(q.features["feature_id"]) == list(p.features["feature_id"])
    assert q.samples["age"].tolist() == [60, 70]
    r = read_any(out)  # read_any recognises bundles
    np.testing.assert_array_equal(r.X, p.X)


def test_inspect_file(mpa4_dir: Path, tmp_path: Path):
    info = inspect_file(mpa4_dir / "S2_profile.txt")
    assert info["ok"] and info["format"] == "metaphlan4"
    assert info["n_samples"] == 1 and info["n_features"] == 3
    assert info["value_scale"] == "percent" and info["leaf_rank"] == "SGB"
    assert info["database"].startswith("mpa_vJan26")
    assert len(info["example_features"]) == 3
    assert any("eukaryotic" in n for n in info["notes"])
    bad = inspect_file(tmp_path / "nope.tsv")
    assert not bad["ok"] and bad["format"] == "unrecognised" and bad["suggestion"]


@pytest.mark.data
def test_cmd_crc_example_loads():
    root = Path("microflow_data/raw/cmd_crc")
    if not (root / "cmd_crc_counts_species.tsv").exists():
        pytest.skip("cmd_crc example not available")
    p = read_any(root / "cmd_crc_counts_species.tsv", root / "cmd_crc_metadata.csv")
    assert p.X.shape == (1146, 914)
    np.testing.assert_allclose(p.X.sum(1), 1.0)
    assert p.source["metadata"]["sample_column"] == "sample_id"
    assert p.samples["study_name"].nunique() == 7

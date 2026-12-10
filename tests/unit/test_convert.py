"""Converters for first-processed tables (BIOM, QIIME 2, ASV + taxonomy, Kraken 2, Bracken, GTDB-Tk)."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from microflow.io.convert import (
    ConvertError,
    convert,
    detect_style,
    normalize_taxonomy,
    read_biom,
    read_taxonomy,
)

SILVA = {
    "asv1": "d__Bacteria; p__Firmicutes; c__Clostridia; o__Lachnospirales; f__Lachnospiraceae; g__Blautia; s__uncultured_bacterium",
    "asv2": "d__Bacteria; p__Firmicutes; c__Clostridia; o__Lachnospirales; f__Lachnospiraceae; g__Lachnospiraceae_NK4A136_group",
    "asv3": "d__Bacteria; p__Proteobacteria; c__Gammaproteobacteria; o__Enterobacterales; f__Enterobacteriaceae; g__Escherichia-Shigella",
    "asv4": "d__Bacteria; p__Bacteroidota; c__Bacteroidia; o__Bacteroidales; f__Bacteroidaceae; g__Bacteroides; s__Bacteroides_fragilis",
    "asv5": "d__Bacteria; p__Firmicutes; c__Clostridia; o__Oscillospirales; f__Ruminococcaceae; g__uncultured",
}


class FakeRef:
    """Minimal GTDB reference: names that 'exist' in GTDB."""

    species_rep = {"s__Bacteroides fragilis": "G1"}
    _names = {
        "d__Bacteria",
        "o__Lachnospirales",
        "f__Lachnospiraceae",
        "g__Blautia",
        "f__Enterobacteriaceae",
        "g__Escherichia",
        "g__Bacteroides",
        "f__Bacteroidaceae",
        "f__Ruminococcaceae",
    }

    def taxon_leaves(self, name):
        return np.array([1]) if name in self._names else np.array([], dtype=int)


def test_normalize_silva_strings():
    n, notes = normalize_taxonomy(SILVA["asv1"], "silva")
    assert n[5] == "g__Blautia" and n[6] == ""  # 'uncultured bacterium' is not a species
    n, notes = normalize_taxonomy(SILVA["asv2"], "silva")
    assert n[5] == "" and n[4] == "f__Lachnospiraceae" and any("informal" in x for x in notes)
    n, _ = normalize_taxonomy(SILVA["asv3"], "silva")
    assert n[5] == "g__Escherichia"
    n, _ = normalize_taxonomy(SILVA["asv4"], "silva")
    assert n[6] == "s__Bacteroides fragilis"
    n, _ = normalize_taxonomy(
        "D_0__Bacteria;D_1__Firmicutes;D_5__Clostridium_sensu_stricto_1", "silva"
    )
    assert n[0] == "d__Bacteria" and n[5] == "g__Clostridium"
    # Greengenes 13_8: species epithet only
    n, _ = normalize_taxonomy(
        "k__Bacteria; p__Bacteroidetes; g__Prevotella; s__copri", "greengenes"
    )
    assert n[0] == "d__Bacteria" and n[6] == "s__Prevotella copri"
    # GTDB names keep their suffixes and placeholder species
    n, _ = normalize_taxonomy(
        "d__Bacteria;p__Bacillota_A;g__Ruminococcus_B;s__Ruminococcus_B gnavus", "gtdb"
    )
    assert n[5] == "g__Ruminococcus_B" and n[6] == "s__Ruminococcus_B gnavus"


def test_detect_style():
    assert detect_style(pd.Series(SILVA)) == "silva"
    assert detect_style(pd.Series(["D_0__Bacteria;D_1__Firmicutes"])) == "silva"
    assert detect_style(pd.Series(["k__Bacteria; p__Firmicutes"])) == "greengenes"
    gt = ["d__Bacteria;p__Bacillota_A;g__Faecalibacterium;s__Faecalibacterium prausnitzii_D"] * 3
    assert detect_style(pd.Series(gt)) == "gtdb"


def test_biom_json_and_hdf5_readers(tmp_path):
    ids, smp = list(SILVA), ["S1", "S2", "S3"]
    m = np.arange(15, dtype=float).reshape(5, 3)
    d = {
        "id": "t",
        "format": "Biological Observation Matrix 1.0.0",
        "type": "OTU table",
        "matrix_type": "sparse",
        "shape": [5, 3],
        "rows": [{"id": i, "metadata": {"taxonomy": SILVA[i].split("; ")}} for i in ids],
        "columns": [{"id": s, "metadata": None} for s in smp],
        "data": [[i, j, float(m[i, j])] for i in range(5) for j in range(3) if m[i, j]],
    }
    p = tmp_path / "t.biom"
    p.write_text(json.dumps(d))
    tab, tax = read_biom(p)
    assert tab.shape == (5, 3) and np.allclose(tab.to_numpy(), m)
    assert tax["asv4"].startswith("d__Bacteria; p__Bacteroidota")
    h5py = pytest.importorskip("h5py")
    import scipy.sparse as sps

    c = sps.csr_matrix(m)
    p2 = tmp_path / "t2.biom"
    with h5py.File(p2, "w") as f:
        f["observation/ids"] = np.array([x.encode() for x in ids])
        f["sample/ids"] = np.array([x.encode() for x in smp])
        f["observation/matrix/data"] = c.data
        f["observation/matrix/indices"] = c.indices
        f["observation/matrix/indptr"] = c.indptr
        levels = [SILVA[i].split("; ") + [""] * (7 - len(SILVA[i].split("; "))) for i in ids]
        f["observation/metadata/taxonomy"] = np.array([[x.encode() for x in r] for r in levels])
    tab2, tax2 = read_biom(p2)
    assert np.allclose(tab2.to_numpy(), m) and tax2["asv2"].endswith("NK4A136_group")


def test_qiime2_artifacts_and_conversion(tmp_path):
    biom_json = {
        "id": "t",
        "matrix_type": "dense",
        "shape": [5, 2],
        "rows": [{"id": i, "metadata": None} for i in SILVA],
        "columns": [{"id": "A", "metadata": None}, {"id": "B", "metadata": None}],
        "data": [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]],
    }
    tq = tmp_path / "table.qza"
    with zipfile.ZipFile(tq, "w") as z:
        z.writestr(
            "u1/metadata.yaml", "uuid: u1\ntype: FeatureTable[Frequency]\nformat: BIOMV210DirFmt\n"
        )
        z.writestr("u1/data/feature-table.biom", json.dumps(biom_json))
    xq = tmp_path / "taxonomy.qza"
    tsv = "Feature ID\tTaxon\tConfidence\n" + "".join(f"{k}\t{v}\t0.9\n" for k, v in SILVA.items())
    with zipfile.ZipFile(xq, "w") as z:
        z.writestr("u2/metadata.yaml", "uuid: u2\ntype: FeatureData[Taxonomy]\n")
        z.writestr("u2/data/taxonomy.tsv", tsv)
    res = convert(tq, taxonomy=xq, ref=FakeRef(), ncbi=False)
    assert res.source_format == "qiime2" and res.style == "silva"
    rep = res.report.set_index("feature_id")
    assert rep.loc["asv1", "resolved_rank"] == "genus"
    assert rep.loc["asv2", "resolved_rank"] == "family"  # informal SILVA group -> family
    assert rep.loc["asv4", "resolved_rank"] == "species"
    assert rep.loc["asv5", "resolved_rank"] == "family"
    assert res.table.sum().tolist() == [25.0, 30.0]  # nothing lost
    out, rep_path = res.write(tmp_path / "profiles.tsv")
    assert out.exists() and rep_path.exists()


def test_dada2_tables(tmp_path):
    seqs = ["ACGT", "TTGA", "GGCC"]
    pd.DataFrame([[10, 0, 5], [3, 7, 0]], index=["S1", "S2"], columns=seqs).to_csv(
        tmp_path / "seqtab.csv"
    )
    pd.DataFrame(
        {
            "Kingdom": ["Bacteria"] * 3,
            "Phylum": ["Bacteroidota", "Firmicutes", "Firmicutes"],
            "Family": ["Bacteroidaceae", "Lachnospiraceae", "Lachnospiraceae"],
            "Genus": ["Bacteroides", "Blautia", None],
            "Species": ["fragilis", None, None],
        },
        index=seqs,
    ).to_csv(tmp_path / "taxa.csv")
    tax = read_taxonomy(tmp_path / "taxa.csv")
    assert tax["ACGT"].startswith("d__Bacteria;p__Bacteroidota")
    res = convert(
        tmp_path / "seqtab.csv", taxonomy=tmp_path / "taxa.csv", ref=FakeRef(), ncbi=False
    )
    rep = res.report.set_index("feature_id")
    assert rep.loc["ACGT", "microflow_feature"].endswith("s__Bacteroides fragilis")
    assert rep.loc["GGCC", "resolved_rank"] == "family"
    assert list(res.table.columns) == ["S1", "S2"]  # samples as columns after orientation


def test_kraken2_and_bracken(tmp_path):
    rep = (
        "10.0\t100\t5\tU\t0\tunclassified\n"
        "90.0\t900\t0\tR\t1\troot\n"
        "80.0\t800\t0\tD\t2\t  Bacteria\n"
        "50.0\t500\t20\tG\t816\t        Bacteroides\n"
        "30.0\t300\t300\tS\t817\t          Bacteroides fragilis\n"
        "15.0\t150\t150\tS\t818\t          Bacteroides thetaiotaomicron\n"
    )
    d = tmp_path / "kr"
    d.mkdir()
    (d / "S1.kreport").write_text(rep)
    (d / "S2.kreport").write_text(rep.replace("300\t300\tS", "100\t100\tS"))
    res = convert(d, ref=None)
    assert res.source_format == "kraken2" and set(res.table.columns) == {"S1", "S2"}
    assert any(lab.endswith("s__Bacteroides fragilis") for lab in res.table.index)
    b = tmp_path / "br"
    b.mkdir()
    (b / "S1.bracken").write_text(
        "name\ttaxonomy_id\ttaxonomy_lvl\tkraken_assigned_reads\tadded_reads\tnew_est_reads\tfraction_total_reads\n"
        "Bacteroides fragilis\t817\tS\t300\t20\t320\t0.6\n"
        "Blautia obeum\t40520\tS\t200\t10\t210\t0.4\n"
    )
    res = convert(b, ref=None)
    assert res.source_format == "bracken" and res.table["S1"].sum() == 530


def test_gtdbtk_with_coverm(tmp_path):
    (tmp_path / "gtdbtk.bac120.summary.tsv").write_text(
        "user_genome\tclassification\n"
        "bin1\td__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;f__Bacteroidaceae;g__Bacteroides;s__Bacteroides fragilis\n"
        "bin2\td__Bacteria;p__Bacillota_A;c__Clostridia;o__Lachnospirales;f__Lachnospiraceae;g__Blautia;s__\n"
    )
    (tmp_path / "coverm.tsv").write_text(
        "Genome\tS1 Relative Abundance (%)\tS2 Relative Abundance (%)\n"
        "unmapped\t40\t50\nbin1.fa\t40\t20\nbin2.fa\t20\t30\n"
    )
    res = convert(
        tmp_path / "gtdbtk.bac120.summary.tsv", abundance=tmp_path / "coverm.tsv", ref=FakeRef()
    )
    assert res.style == "gtdb" and list(res.table.columns) == ["S1", "S2"]
    assert res.table.to_numpy().sum() == 110


def test_missing_taxonomy_is_explained(tmp_path):
    pd.DataFrame({"S1": [1, 2]}, index=["a", "b"]).to_csv(tmp_path / "t.tsv", sep="\t")
    with pytest.raises(ConvertError, match="no taxonomy"):
        convert(tmp_path / "t.tsv")


def test_names_check_flags_invented_names():
    from microflow.taxonomy.names import check_lineages

    class Ref(FakeRef):
        def node_for_lineage(self, lin):
            for r in range(6, -1, -1):
                if lin[r] and (lin[r] in self.species_rep or self.taxon_leaves(lin[r]).size):
                    return 0, ("domain", "phylum", "class", "order", "family", "genus", "species")[
                        r
                    ]
            return None

    res = check_lineages(
        Ref(),
        [
            "d__Bacteria;o__Lachnospirales;f__Lachnospiraceae;g__Blautia",
            "d__Bacteria;f__Lachnospiraceae;g__Fakeococcus;s__Fakeococcus inventus",
        ],
    )
    assert res["ok"].tolist() == [True, False]
    assert res.loc[1, "placed_at"] == "family" and "g__Fakeococcus" in res.loc[1, "unknown_names"]

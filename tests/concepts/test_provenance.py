"""Tests for ``microflow.concepts.provenance``.

These tests pin behavior that the rest of the package depends on:
    * ``CacheKey`` is the unit of cache identity used by every MCP tool
      (see ``.claude/rules/mcp-server-conventions.md`` line 46). It must be
      deterministic across Python sessions and Pydantic versions.
    * ``QCStatus`` carries QC verdicts to the report and downstream gates.
      A non-finite metric here would silently poison downstream comparisons.
    * ``ProvenanceRecord`` MUST round-trip to the TOML schema documented in
      ``.claude/rules/data-cache-manifest.md`` lines 29-56. Any drift breaks
      the audit trail.
    * ``ManifestRecord`` represents a bundled-asset entry. It must reject
      ``http://`` URLs - bundled-asset integrity depends on TLS.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from pydantic import BaseModel, ValidationError

from microflow.concepts.provenance import (
    BackendSnapshot,
    CacheKey,
    ManifestRecord,
    PipelineVersions,
    ProvenanceInfo,
    ProvenanceRecord,
    QCStatus,
    ReproducibilityInfo,
)

# ----------------------------------------------------------------------------
# CacheKey
# ----------------------------------------------------------------------------


SHA256_OF_EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


class _DummyModel(BaseModel):
    """Helper Pydantic model used in CacheKey.from_payload tests."""

    a: int
    b: str


class TestCacheKey:
    def test_accepts_valid_lowercase_sha256_hex(self) -> None:
        key = CacheKey(digest=SHA256_OF_EMPTY)
        assert key.digest == SHA256_OF_EMPTY
        assert key.algorithm == "sha256"

    def test_rejects_uppercase_hex(self) -> None:
        with pytest.raises(ValidationError):
            CacheKey(digest=SHA256_OF_EMPTY.upper())

    def test_rejects_short_digest(self) -> None:
        with pytest.raises(ValidationError):
            CacheKey(digest="abc123")

    def test_rejects_long_digest(self) -> None:
        with pytest.raises(ValidationError):
            CacheKey(digest=SHA256_OF_EMPTY + "00")

    def test_rejects_non_hex_chars(self) -> None:
        bad = "z" * 64
        with pytest.raises(ValidationError):
            CacheKey(digest=bad)

    def test_is_frozen(self) -> None:
        key = CacheKey(digest=SHA256_OF_EMPTY)
        with pytest.raises(ValidationError):
            key.digest = "0" * 64  # type: ignore[misc]

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            CacheKey(digest=SHA256_OF_EMPTY, extra_field=1)  # type: ignore[call-arg]

    def test_from_payload_is_deterministic_across_calls(self) -> None:
        payload = {"a": 1, "b": "hello"}
        k1 = CacheKey.from_payload(payload)
        k2 = CacheKey.from_payload(payload)
        assert k1.digest == k2.digest

    def test_from_payload_distinguishes_inputs(self) -> None:
        k_small = CacheKey.from_payload({"a": 1})
        k_other = CacheKey.from_payload({"a": 2})
        assert k_small.digest != k_other.digest

    def test_from_payload_is_dict_key_order_independent(self) -> None:
        k_ab = CacheKey.from_payload({"a": 1, "b": 2})
        k_ba = CacheKey.from_payload({"b": 2, "a": 1})
        assert k_ab.digest == k_ba.digest

    def test_from_payload_accepts_pydantic_model(self) -> None:
        m = _DummyModel(a=1, b="hello")
        k_model = CacheKey.from_payload(m)
        k_dict = CacheKey.from_payload({"a": 1, "b": "hello"})
        assert k_model.digest == k_dict.digest

    def test_from_payload_rejects_unsupported_type(self) -> None:
        with pytest.raises(TypeError):
            CacheKey.from_payload(42)  # type: ignore[arg-type]

    def test_to_filename_uses_first_16_chars_of_digest(self) -> None:
        key = CacheKey(digest=SHA256_OF_EMPTY)
        assert key.to_filename(prefix="ibd_cohort") == f"ibd_cohort-{SHA256_OF_EMPTY[:16]}.parquet"

    def test_to_filename_custom_suffix(self) -> None:
        key = CacheKey(digest=SHA256_OF_EMPTY)
        assert key.to_filename(prefix="emb", suffix=".npy") == f"emb-{SHA256_OF_EMPTY[:16]}.npy"


# ----------------------------------------------------------------------------
# QCStatus
# ----------------------------------------------------------------------------


class TestQCStatus:
    def _now(self) -> datetime:
        return datetime.now(tz=UTC)

    def test_pass_status_constructs(self) -> None:
        qc = QCStatus(
            step="greengenes2_placement",
            status="pass",
            metrics={"placement_fraction": 0.98},
            message="Greengenes2 placement above 95 percent.",
            timestamp=self._now(),
        )
        assert qc.status == "pass"
        assert qc.metrics["placement_fraction"] == pytest.approx(0.98)

    def test_invalid_status_literal_rejected(self) -> None:
        with pytest.raises(ValidationError):
            QCStatus(
                step="x",
                status="OK",  # type: ignore[arg-type]
                metrics={},
                message="m",
                timestamp=self._now(),
            )

    @pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
    def test_metrics_must_be_finite(self, bad_value: float) -> None:
        with pytest.raises(ValidationError):
            QCStatus(
                step="x",
                status="warn",
                metrics={"m": bad_value},
                message="m",
                timestamp=self._now(),
            )

    def test_is_frozen(self) -> None:
        qc = QCStatus(
            step="x",
            status="pass",
            metrics={"m": 0.5},
            message="ok",
            timestamp=self._now(),
        )
        with pytest.raises(ValidationError):
            qc.status = "fail"  # type: ignore[misc]

    def test_timestamp_must_be_timezone_aware(self) -> None:
        naive = datetime(2026, 5, 14, 12, 0, 0)
        with pytest.raises(ValidationError):
            QCStatus(
                step="x",
                status="pass",
                metrics={},
                message="m",
                timestamp=naive,
            )


# ----------------------------------------------------------------------------
# ProvenanceRecord (and nested types)
# ----------------------------------------------------------------------------


def _minimal_provenance_kwargs() -> dict[str, object]:
    """Return constructor kwargs for a minimal valid ProvenanceRecord."""
    artifact_digest = "a" * 64
    input_digest = "b" * 64
    return {
        "artifact_path": "data/processed/gmrepo_v3/ibd_cohort_v1.parquet",
        "artifact_sha256": artifact_digest,
        "created_at": datetime(2026, 5, 13, 15, 24, 1, tzinfo=UTC),
        "provenance": ProvenanceInfo(
            server="db_gmrepo",
            server_version="0.3.1",
            tool_call="search_projects",
            input_hash=input_digest,
        ),
    }


class TestProvenanceRecord:
    def test_minimal_record_constructs(self) -> None:
        rec = ProvenanceRecord(**_minimal_provenance_kwargs())  # type: ignore[arg-type]
        assert rec.artifact_sha256 == "a" * 64
        assert rec.backend_snapshot is None
        # defaults are populated
        assert isinstance(rec.pipeline_versions, PipelineVersions)
        assert isinstance(rec.reproducibility, ReproducibilityInfo)

    def test_with_full_backend_snapshot(self) -> None:
        kwargs = _minimal_provenance_kwargs()
        kwargs["backend_snapshot"] = BackendSnapshot(
            source="GMrepo v3",
            snapshot_date=date(2026, 4, 15),
            backend_version="3.0",
        )
        rec = ProvenanceRecord(**kwargs)  # type: ignore[arg-type]
        assert rec.backend_snapshot is not None
        assert rec.backend_snapshot.snapshot_date == date(2026, 4, 15)

    def test_invalid_artifact_sha256_rejected(self) -> None:
        kwargs = _minimal_provenance_kwargs()
        kwargs["artifact_sha256"] = "not-a-hash"
        with pytest.raises(ValidationError):
            ProvenanceRecord(**kwargs)  # type: ignore[arg-type]

    def test_created_at_must_be_timezone_aware(self) -> None:
        kwargs = _minimal_provenance_kwargs()
        kwargs["created_at"] = datetime(2026, 5, 13, 15, 24, 1)
        with pytest.raises(ValidationError):
            ProvenanceRecord(**kwargs)  # type: ignore[arg-type]

    def test_created_at_must_be_utc(self) -> None:
        kwargs = _minimal_provenance_kwargs()
        # Pacific timezone is not UTC.
        pacific = timezone(timedelta(hours=-8))
        kwargs["created_at"] = datetime(2026, 5, 13, 15, 24, 1, tzinfo=pacific)
        with pytest.raises(ValidationError):
            ProvenanceRecord(**kwargs)  # type: ignore[arg-type]

    def test_circular_dependency_rejected(self) -> None:
        kwargs = _minimal_provenance_kwargs()
        same_hash = "c" * 64
        kwargs["artifact_sha256"] = same_hash
        kwargs["provenance"] = ProvenanceInfo(
            server="x",
            server_version="0.0.1",
            tool_call="x",
            input_hash=same_hash,
        )
        with pytest.raises(ValidationError):
            ProvenanceRecord(**kwargs)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        rec = ProvenanceRecord(**_minimal_provenance_kwargs())  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            rec.artifact_sha256 = "0" * 64  # type: ignore[misc]

    def test_extra_fields_forbidden(self) -> None:
        kwargs = _minimal_provenance_kwargs()
        kwargs["unknown"] = "x"
        with pytest.raises(ValidationError):
            ProvenanceRecord(**kwargs)  # type: ignore[arg-type]

    def test_dump_dict_matches_toml_schema_structure(self) -> None:
        """The serialized dict must use the nested-table layout from the rule file.

        ``.claude/rules/data-cache-manifest.md`` lines 29-56 specify:
        top-level keys (artifact_path, artifact_sha256, created_at)
        plus four nested tables (provenance, backend_snapshot,
        pipeline_versions, reproducibility).
        """
        kwargs = _minimal_provenance_kwargs()
        kwargs["backend_snapshot"] = BackendSnapshot(
            source="GMrepo v3",
            snapshot_date=date(2026, 4, 15),
            backend_version="3.0",
        )
        rec = ProvenanceRecord(**kwargs)  # type: ignore[arg-type]
        d = rec.model_dump(mode="json")
        assert set(d.keys()) >= {
            "artifact_path",
            "artifact_sha256",
            "created_at",
            "provenance",
            "backend_snapshot",
            "pipeline_versions",
            "reproducibility",
        }
        assert isinstance(d["provenance"], dict)
        assert d["provenance"]["server"] == "db_gmrepo"

    def test_round_trip_through_model_dump(self) -> None:
        rec = ProvenanceRecord(**_minimal_provenance_kwargs())  # type: ignore[arg-type]
        dumped = rec.model_dump_json()
        restored = ProvenanceRecord.model_validate_json(dumped)
        assert restored == rec


# ----------------------------------------------------------------------------
# ManifestRecord
# ----------------------------------------------------------------------------


class TestManifestRecord:
    def test_minimal_record_constructs_via_alias(self) -> None:
        """Construction via the TOML alias 'bytes' must work."""
        rec = ManifestRecord(
            name="greengenes2-2024.09.qza",
            version="2024.09",
            url="https://data.qiime2.org/2024.10/common/sepp-refs-gg-13-8.qza",
            digest="d" * 64,
            bytes=123456,
            purpose="Greengenes2 SEPP backbone tree for ASV placement.",
        )
        assert rec.algorithm == "sha256"
        # The canonical Python attribute is size_bytes (bytes is alias-only).
        assert rec.size_bytes == 123456

    def test_minimal_record_constructs_via_python_name(self) -> None:
        """Construction via the canonical name 'size_bytes' must also work."""
        rec = ManifestRecord(
            name="x",
            version="0.0.1",
            url="https://example.org/x.bin",
            digest="d" * 64,
            size_bytes=42,
            purpose="x",
        )
        assert rec.size_bytes == 42

    def test_http_url_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ManifestRecord(
                name="x",
                version="0.0.1",
                url="http://insecure.example/x.bin",
                digest="d" * 64,
                size_bytes=1,
                purpose="x",
            )

    def test_size_bytes_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            ManifestRecord(
                name="x",
                version="0.0.1",
                url="https://example.org/x.bin",
                digest="d" * 64,
                size_bytes=0,
                purpose="x",
            )

    def test_invalid_digest_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ManifestRecord(
                name="x",
                version="0.0.1",
                url="https://example.org/x.bin",
                digest="not-a-hash",
                size_bytes=1,
                purpose="x",
            )

    def test_is_frozen(self) -> None:
        rec = ManifestRecord(
            name="x",
            version="0.0.1",
            url="https://example.org/x.bin",
            digest="d" * 64,
            size_bytes=1,
            purpose="x",
        )
        with pytest.raises(ValidationError):
            rec.size_bytes = 2  # type: ignore[misc]

    def test_toml_round_trip_via_alias(self) -> None:
        """TOML serialization uses the 'bytes' key; round-trip must restore."""
        rec = ManifestRecord(
            name="x",
            version="0.0.1",
            url="https://example.org/x.bin",
            digest="d" * 64,
            size_bytes=1,
            purpose="x",
        )
        # by_alias=True emits 'bytes' (TOML schema key).
        dumped = rec.model_dump(by_alias=True, mode="json")
        assert "bytes" in dumped
        assert "size_bytes" not in dumped
        restored = ManifestRecord.model_validate(dumped)
        assert restored == rec

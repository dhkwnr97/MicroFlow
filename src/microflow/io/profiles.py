"""In-memory profile container shared by all readers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ProfileSet:
    """Samples x features relative abundances plus metadata.

    samples:  DataFrame indexed by sample_id (metadata columns)
    features: DataFrame with at least ``feature_id``; for placement either
              ``gtdb_lineage`` (GTDB-style string) or ``ncbi_taxid`` / ``ncbi_name``
    X:        (n_samples, n_features) nonnegative; rows are rescaled to sum to 1
              after placement (relative abundance among placed taxa)
    """

    samples: pd.DataFrame
    features: pd.DataFrame
    X: np.ndarray
    source: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.X.shape != (len(self.samples), len(self.features)):
            raise ValueError(
                f"X shape {self.X.shape} does not match samples x features "
                f"({len(self.samples)}, {len(self.features)})"
            )
        if np.any(self.X < 0) or not np.all(np.isfinite(self.X)):
            raise ValueError("abundances must be finite and nonnegative")

    @classmethod
    def from_long(
        cls,
        long: pd.DataFrame,
        samples: pd.DataFrame,
        *,
        sample_col: str,
        feature_col: str,
        value_col: str,
        features: pd.DataFrame | None = None,
        source: dict | None = None,
    ) -> ProfileSet:
        samples = samples.copy()
        ids = pd.Index(samples.index.astype(str))
        samples.index = ids
        long = long[long[sample_col].astype(str).isin(ids)]
        fids = pd.Index(sorted(long[feature_col].astype(str).unique()))
        r = ids.get_indexer(long[sample_col].astype(str))
        c = fids.get_indexer(long[feature_col].astype(str))
        X = np.zeros((len(ids), len(fids)))
        np.add.at(X, (r, c), long[value_col].to_numpy(dtype=float))
        if features is None:
            features = pd.DataFrame({"feature_id": fids})
        else:
            features = features.set_index("feature_id").reindex(fids).reset_index()
        return cls(samples, features, X, source or {})

    def subset(self, sample_ids) -> ProfileSet:
        idx = self.samples.index.get_indexer(pd.Index(sample_ids).astype(str))
        if np.any(idx < 0):
            raise KeyError("unknown sample ids")
        return ProfileSet(self.samples.iloc[idx], self.features, self.X[idx], self.source)

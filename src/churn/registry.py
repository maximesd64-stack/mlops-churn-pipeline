"""File-based model registry with versions, a production stage and integrity checks.

Layout::

    registry/<model_name>/
        registry.json          # versions, metrics, which one is in production
        v1/model.joblib
        v1/metadata.json

joblib files are pickles, and loading a pickle can run code: the SHA-256 of each
model file is recorded at registration and verified before every load.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib


class RegistryError(RuntimeError):
    pass


class IntegrityError(RegistryError):
    pass


@dataclass(frozen=True)
class LoadedModel:
    version: int
    model: Any
    metadata: dict[str, Any]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


class ModelRegistry:
    def __init__(self, root: str | Path, model_name: str = "churn") -> None:
        self.root = Path(root) / model_name
        self.index_path = self.root / "registry.json"

    def _index(self) -> dict[str, Any]:
        if self.index_path.exists():
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        return {"production": None, "versions": []}

    def versions(self) -> list[dict[str, Any]]:
        return self._index()["versions"]

    @property
    def production_version(self) -> int | None:
        return self._index()["production"]

    def register(self, model: Any, metadata: dict[str, Any]) -> int:
        index = self._index()
        version = max((v["version"] for v in index["versions"]), default=0) + 1
        directory = self.root / f"v{version}"
        directory.mkdir(parents=True, exist_ok=False)

        model_path = directory / "model.joblib"
        joblib.dump(model, model_path)
        entry = {
            "version": version,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "sha256": _sha256(model_path),
            "model_type": metadata.get("model_type"),
            "metrics": metadata.get("test_metrics", {}),
        }
        _write_json(directory / "metadata.json", {**metadata, **entry})
        index["versions"].append(entry)
        _write_json(self.index_path, index)
        return version

    def promote(self, version: int) -> None:
        index = self._index()
        if not any(v["version"] == version for v in index["versions"]):
            raise RegistryError(f"unknown version {version}")
        index["production"] = version
        _write_json(self.index_path, index)

    def maybe_promote(self, version: int, metric: str = "roc_auc", tolerance: float = 0.0) -> bool:
        """Promote ``version`` unless it is worse than production by more than ``tolerance``."""
        index = self._index()
        by_version = {v["version"]: v for v in index["versions"]}
        current = index["production"]
        if current is not None:
            new_score = by_version[version]["metrics"][metric]
            if new_score < by_version[current]["metrics"][metric] - tolerance:
                return False
        self.promote(version)
        return True

    def load(self, version: int | None = None) -> LoadedModel:
        index = self._index()
        version = version if version is not None else index["production"]
        if version is None:
            raise RegistryError("no model in production; train one first")
        entry = next((v for v in index["versions"] if v["version"] == version), None)
        if entry is None:
            raise RegistryError(f"unknown version {version}")
        directory = self.root / f"v{version}"
        model_path = directory / "model.joblib"
        if _sha256(model_path) != entry["sha256"]:
            raise IntegrityError(f"model file of version {version} was modified; refusing to load")
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        return LoadedModel(version, joblib.load(model_path), metadata)

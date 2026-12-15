"""Typed configuration loaded from a TOML file."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataConfig:
    n_rows: int = 20_000
    seed: int = 42


@dataclass(frozen=True)
class TrainConfig:
    test_size: float = 0.2
    cv_folds: int = 5
    seed: int = 42
    models: tuple[str, ...] = ("logistic_regression", "random_forest", "hist_gradient_boosting")


@dataclass(frozen=True)
class CostConfig:
    false_negative: float = 300.0
    false_positive: float = 40.0


@dataclass(frozen=True)
class Config:
    model_name: str = "churn"
    artifacts_dir: Path = Path("artifacts")
    promotion_tolerance: float = 0.005
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    cost: CostConfig = field(default_factory=CostConfig)

    @property
    def registry_dir(self) -> Path:
        return self.artifacts_dir / "registry"

    @property
    def runs_file(self) -> Path:
        return self.artifacts_dir / "runs.jsonl"


def _build(cls: type, values: dict[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    if "models" in values:
        values = {**values, "models": tuple(values["models"])}
    return cls(**values)


def load_config(path: str | Path | None = None) -> Config:
    if path is None:
        return Config()
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    sections = {
        "data": _build(DataConfig, raw.pop("data", {})),
        "train": _build(TrainConfig, raw.pop("train", {})),
        "cost": _build(CostConfig, raw.pop("cost", {})),
    }
    if "artifacts_dir" in raw:
        raw["artifacts_dir"] = Path(raw["artifacts_dir"])
    return _build(Config, {**raw, **sections})

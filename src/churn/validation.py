"""Declarative data contract, checked before training and on incoming batches."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from churn.data import CONTRACTS, INTERNET_SERVICES, PAYMENT_METHODS

ID_COLUMN = "customer_id"
TARGET = "churn"


@dataclass(frozen=True)
class NumericColumn:
    name: str
    min: float
    max: float
    integer: bool = False
    nullable: bool = False


@dataclass(frozen=True)
class CategoricalColumn:
    name: str
    categories: tuple[str, ...]


SCHEMA: tuple[NumericColumn | CategoricalColumn, ...] = (
    NumericColumn("tenure_months", 0, 120, integer=True),
    CategoricalColumn("contract", CONTRACTS),
    NumericColumn("monthly_charges", 0, 500),
    NumericColumn("total_charges", 0, 100_000, nullable=True),
    CategoricalColumn("internet_service", INTERNET_SERVICES),
    CategoricalColumn("payment_method", PAYMENT_METHODS),
    NumericColumn("support_calls_90d", 0, 100, integer=True),
    NumericColumn("num_products", 1, 10, integer=True),
    NumericColumn("paperless_billing", 0, 1, integer=True),
    NumericColumn("senior", 0, 1, integer=True),
)
FEATURE_COLUMNS = [column.name for column in SCHEMA]


@dataclass
class ValidationReport:
    n_rows: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


class DataValidationError(ValueError):
    def __init__(self, report: ValidationReport) -> None:
        super().__init__("; ".join(report.errors))
        self.report = report


def _check_numeric(df: pd.DataFrame, col: NumericColumn, report: ValidationReport, max_null: float):
    values = pd.to_numeric(df[col.name], errors="coerce")
    not_numeric = values.isna() & df[col.name].notna()
    if not_numeric.any():
        report.errors.append(f"{col.name}: {int(not_numeric.sum())} non-numeric values")
    nulls = int(df[col.name].isna().sum())
    if nulls and not col.nullable:
        report.errors.append(f"{col.name}: {nulls} missing values")
    elif nulls / len(df) > max_null:
        report.warnings.append(f"{col.name}: {nulls / len(df):.1%} missing values")
    present = values.dropna()
    out_of_range = int(((present < col.min) | (present > col.max)).sum())
    if out_of_range:
        report.errors.append(f"{col.name}: {out_of_range} values outside [{col.min}, {col.max}]")
    if col.integer and (present != present.round()).any():
        report.errors.append(f"{col.name}: non-integer values")


def _check_categorical(df: pd.DataFrame, col: CategoricalColumn, report: ValidationReport):
    if df[col.name].isna().any():
        report.errors.append(f"{col.name}: {int(df[col.name].isna().sum())} missing values")
    unknown = set(df[col.name].dropna().unique()) - set(col.categories)
    if unknown:
        shown = sorted(map(str, unknown))[:5]
        report.errors.append(f"{col.name}: unknown categories {shown}")


def validate(
    df: pd.DataFrame, require_target: bool = True, max_null_rate: float = 0.05
) -> ValidationReport:
    report = ValidationReport(n_rows=len(df))
    if df.empty:
        report.errors.append("dataset is empty")
        return report

    required = [ID_COLUMN, *FEATURE_COLUMNS] + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        report.errors.append(f"missing columns: {missing}")
        return report

    duplicates = int(df[ID_COLUMN].duplicated().sum())
    if duplicates:
        report.errors.append(f"{ID_COLUMN}: {duplicates} duplicated ids")
    for column in SCHEMA:
        if isinstance(column, NumericColumn):
            _check_numeric(df, column, report, max_null_rate)
        else:
            _check_categorical(df, column, report)
    if require_target:
        bad = ~df[TARGET].isin([0, 1])
        if bad.any():
            report.errors.append(f"{TARGET}: {int(bad.sum())} values not in {{0, 1}}")
        elif df[TARGET].nunique() < 2:
            report.errors.append(f"{TARGET}: only one class present")
    return report

from pathlib import Path
import json

import pandas as pd
from pandas.testing import assert_series_equal


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "default_of_credit_card_clients.xls"
)

CLEANED_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "default_of_credit_card_clients_cleaned.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "data_quality"
REPORT_FILE = REPORT_DIR / "raw_vs_cleaned_report.json"


# ============================================================
# COLUMN MAPPING
# ============================================================

RENAME_MAP = {
    "ID": "id",
    "LIMIT_BAL": "limit_bal",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marriage",
    "AGE": "age",
    "PAY_0": "pay_0",
    "PAY_2": "pay_2",
    "PAY_3": "pay_3",
    "PAY_4": "pay_4",
    "PAY_5": "pay_5",
    "PAY_6": "pay_6",
    "BILL_AMT1": "bill_amt1",
    "BILL_AMT2": "bill_amt2",
    "BILL_AMT3": "bill_amt3",
    "BILL_AMT4": "bill_amt4",
    "BILL_AMT5": "bill_amt5",
    "BILL_AMT6": "bill_amt6",
    "PAY_AMT1": "pay_amt1",
    "PAY_AMT2": "pay_amt2",
    "PAY_AMT3": "pay_amt3",
    "PAY_AMT4": "pay_amt4",
    "PAY_AMT5": "pay_amt5",
    "PAY_AMT6": "pay_amt6",
    "default payment next month": "default_payment_next_month",
}


# ============================================================
# LOAD DATA
# ============================================================

def load_raw() -> pd.DataFrame:
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Raw dataset not found:\n{RAW_FILE}"
        )

    return pd.read_excel(
        RAW_FILE,
        sheet_name="Data",
        header=1,
    )


def load_cleaned() -> pd.DataFrame:
    if not CLEANED_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found:\n{CLEANED_FILE}"
        )

    return pd.read_csv(CLEANED_FILE)


# ============================================================
# VALIDATION HELPERS
# ============================================================

def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def series_equal(
    raw_series: pd.Series,
    cleaned_series: pd.Series,
    name: str,
) -> None:
    try:
        assert_series_equal(
            raw_series.reset_index(drop=True),
            cleaned_series.reset_index(drop=True),
            check_names=False,
            check_dtype=False,
        )
    except AssertionError as exc:
        raise AssertionError(
            f"Unexpected changes detected in '{name}'.\n{exc}"
        ) from exc


# ============================================================
# COMPARISON
# ============================================================

def compare_datasets(
    raw: pd.DataFrame,
    cleaned: pd.DataFrame,
) -> dict:

    report = {}

    # --------------------------------------------------------
    # Shape
    # --------------------------------------------------------

    report["shape"] = {
        "raw_rows": int(raw.shape[0]),
        "cleaned_rows": int(cleaned.shape[0]),
        "raw_columns": int(raw.shape[1]),
        "cleaned_columns": int(cleaned.shape[1]),
    }

    check(
        raw.shape[0] == cleaned.shape[0],
        "Row count changed unexpectedly.",
    )

    check(
        raw.shape[1] == cleaned.shape[1],
        "Column count changed unexpectedly.",
    )

    # --------------------------------------------------------
    # Expected cleaned columns
    # --------------------------------------------------------

    expected_cleaned_columns = list(RENAME_MAP.values())

    check(
        list(cleaned.columns) == expected_cleaned_columns,
        "Cleaned dataset columns do not match the expected schema.",
    )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    raw_missing = int(raw.isna().sum().sum())
    cleaned_missing = int(cleaned.isna().sum().sum())

    report["missing_values"] = {
        "raw": raw_missing,
        "cleaned": cleaned_missing,
    }

    check(
        cleaned_missing == 0,
        "Cleaning introduced missing values.",
    )

    # --------------------------------------------------------
    # ID preservation
    # --------------------------------------------------------

    report["id"] = {
        "raw_unique": int(raw["ID"].nunique()),
        "cleaned_unique": int(cleaned["id"].nunique()),
        "same_ids": bool(
            set(raw["ID"]) == set(cleaned["id"])
        ),
    }

    check(
        raw["ID"].nunique() == cleaned["id"].nunique(),
        "Number of unique IDs changed.",
    )

    check(
        set(raw["ID"]) == set(cleaned["id"]),
        "Customer IDs changed during cleaning.",
    )

    # --------------------------------------------------------
    # Target preservation
    # --------------------------------------------------------

    series_equal(
        raw["default payment next month"],
        cleaned["default_payment_next_month"],
        "target",
    )

    report["target"] = {
        "raw_distribution": {
            str(k): int(v)
            for k, v in raw["default payment next month"]
            .value_counts()
            .sort_index()
            .items()
        },
        "cleaned_distribution": {
            str(k): int(v)
            for k, v in cleaned["default_payment_next_month"]
            .value_counts()
            .sort_index()
            .items()
        },
    }

    # --------------------------------------------------------
    # EDUCATION
    # Expected:
    # 0, 5, 6 -> 4
    # --------------------------------------------------------

    expected_education = raw["EDUCATION"].replace({
        0: 4,
        5: 4,
        6: 4,
    })

    series_equal(
        expected_education,
        cleaned["education"],
        "EDUCATION",
    )

    education_changed = int(
        (raw["EDUCATION"] != cleaned["education"]).sum()
    )

    report["education"] = {
        "values_changed": education_changed,
        "expected_mapping": {
            "0": 4,
            "5": 4,
            "6": 4,
        },
        "raw_distribution": {
            str(k): int(v)
            for k, v in raw["EDUCATION"]
            .value_counts()
            .sort_index()
            .items()
        },
        "cleaned_distribution": {
            str(k): int(v)
            for k, v in cleaned["education"]
            .value_counts()
            .sort_index()
            .items()
        },
    }

    # --------------------------------------------------------
    # MARRIAGE
    # Expected:
    # 0 -> 3
    # --------------------------------------------------------

    expected_marriage = raw["MARRIAGE"].replace({
        0: 3,
    })

    series_equal(
        expected_marriage,
        cleaned["marriage"],
        "MARRIAGE",
    )

    marriage_changed = int(
        (raw["MARRIAGE"] != cleaned["marriage"]).sum()
    )

    report["marriage"] = {
        "values_changed": marriage_changed,
        "expected_mapping": {
            "0": 3,
        },
        "raw_distribution": {
            str(k): int(v)
            for k, v in raw["MARRIAGE"]
            .value_counts()
            .sort_index()
            .items()
        },
        "cleaned_distribution": {
            str(k): int(v)
            for k, v in cleaned["marriage"]
            .value_counts()
            .sort_index()
            .items()
        },
    }

    # --------------------------------------------------------
    # All other features must remain unchanged
    # --------------------------------------------------------

    unchanged_columns = [
        ("LIMIT_BAL", "limit_bal"),
        ("SEX", "sex"),
        ("AGE", "age"),
        ("PAY_0", "pay_0"),
        ("PAY_2", "pay_2"),
        ("PAY_3", "pay_3"),
        ("PAY_4", "pay_4"),
        ("PAY_5", "pay_5"),
        ("PAY_6", "pay_6"),
        ("BILL_AMT1", "bill_amt1"),
        ("BILL_AMT2", "bill_amt2"),
        ("BILL_AMT3", "bill_amt3"),
        ("BILL_AMT4", "bill_amt4"),
        ("BILL_AMT5", "bill_amt5"),
        ("BILL_AMT6", "bill_amt6"),
        ("PAY_AMT1", "pay_amt1"),
        ("PAY_AMT2", "pay_amt2"),
        ("PAY_AMT3", "pay_amt3"),
        ("PAY_AMT4", "pay_amt4"),
        ("PAY_AMT5", "pay_amt5"),
        ("PAY_AMT6", "pay_amt6"),
    ]

    unchanged_results = {}

    for raw_column, cleaned_column in unchanged_columns:
        series_equal(
            raw[raw_column],
            cleaned[cleaned_column],
            raw_column,
        )

        unchanged_results[raw_column] = True

    report["unchanged_columns"] = unchanged_results

    # --------------------------------------------------------
    # Total modifications
    # --------------------------------------------------------

    report["modifications"] = {
        "education_cells_changed": education_changed,
        "marriage_cells_changed": marriage_changed,
        "total_cells_changed": (
            education_changed + marriage_changed
        ),
    }

    # --------------------------------------------------------
    # Final conclusion
    # --------------------------------------------------------

    report["validation"] = {
        "passed": True,
        "conclusion": (
            "Cleaning V1 performed exactly the expected "
            "EDUCATION and MARRIAGE transformations while "
            "preserving row count, IDs, target, PAY_* values, "
            "BILL_AMT* values and PAY_AMT* values."
        ),
    }

    return report


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("RAW VS CLEANED DATA VALIDATION")
    print("=" * 70)

    raw = load_raw()
    cleaned = load_cleaned()

    print(f"\nRaw dataset     : {raw.shape}")
    print(f"Cleaned dataset : {cleaned.shape}")

    report = compare_datasets(raw, cleaned)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("VALIDATION PASSED ✅")
    print("=" * 70)

    print(
        f"\nEDUCATION values changed : "
        f"{report['modifications']['education_cells_changed']}"
    )

    print(
        f"MARRIAGE values changed  : "
        f"{report['modifications']['marriage_cells_changed']}"
    )

    print(
        f"Total cells changed      : "
        f"{report['modifications']['total_cells_changed']}"
    )

    print(f"\nReport saved to:")
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
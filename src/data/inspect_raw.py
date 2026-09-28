from pathlib import Path
import json
import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SHEET = "Data"
EXPECTED_HEADER_ROW = 1
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "default_of_credit_card_clients.xls"
REPORT_DIR = PROJECT_ROOT / "reports" / "data_quality"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def inspect_dataset(df: pd.DataFrame) -> dict:
    target = "default payment next month"

    report = {
        "shape": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
        },
        "columns": list(df.columns),
        "dtypes": {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        },
        "missing_values": {
            column: int(value)
            for column, value in df.isna().sum().items()
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_id_count": (
            int(df["ID"].nunique())
            if "ID" in df.columns
            else None
        ),
        "target_distribution": (
            {
                str(k): int(v)
                for k, v in df[target].value_counts(dropna=False).items()
            }
            if target in df.columns
            else {}
        ),
        "numeric_summary": {
            column: {
                "min": float(df[column].min()),
                "max": float(df[column].max()),
                "mean": float(df[column].mean()),
                "median": float(df[column].median()),
                "std": float(df[column].std()),
            }
            for column in df.select_dtypes(include=np.number).columns
        },
    }

    return report


def main() -> None:
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_FILE}"
        )

    print(f"Loading: {RAW_FILE}")

    df = pd.read_excel(
        RAW_FILE,
        sheet_name=EXPECTED_SHEET,
        header=EXPECTED_HEADER_ROW
    )

    print("\n========== SHAPE ==========")
    print(df.shape)

    print("\n========== COLUMNS ==========")
    print(df.columns.tolist())

    print("\n========== DATA TYPES ==========")
    print(df.dtypes)

    print("\n========== MISSING VALUES ==========")
    print(df.isna().sum())

    print("\n========== DUPLICATES ==========")
    print("Exact duplicate rows:", df.duplicated().sum())

    print("\n========== ID ==========")
    if "ID" in df.columns:
        print("Unique IDs:", df["ID"].nunique())
        print("Rows:", len(df))

    print("\n========== TARGET ==========")
    target = "default payment next month"

    if target in df.columns:
        print(df[target].value_counts())
        print(
            df[target].value_counts(normalize=True)
            .rename("proportion")
        )

    print("\n========== EDUCATION ==========")
    if "EDUCATION" in df.columns:
        print(df["EDUCATION"].value_counts().sort_index())

    print("\n========== MARRIAGE ==========")
    if "MARRIAGE" in df.columns:
        print(df["MARRIAGE"].value_counts().sort_index())

    pay_columns = [
        column for column in df.columns
        if column.startswith("PAY_")
        and column != "PAY_AMT1"
    ]

    print("\n========== PAYMENT STATUS ==========")
    for column in pay_columns:
        print(f"\n{column}")
        print(df[column].value_counts().sort_index())

    print("\n========== NUMERIC SUMMARY ==========")
    print(df.describe().T)

    report = inspect_dataset(df)

    output_file = REPORT_DIR / "raw_data_profile.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"\nReport saved to: {output_file}")


if __name__ == "__main__":
    main()
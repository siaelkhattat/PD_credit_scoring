from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "default_of_credit_card_clients.xls"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "default_of_credit_card_clients_cleaned.csv"
)


REQUIRED_COLUMNS = {
    "ID",
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
    "default payment next month",
}


def load_raw_data() -> pd.DataFrame:
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_FILE}"
        )

    return pd.read_excel(
        RAW_FILE,
        sheet_name="Data",
        header=1
    )


def validate_schema(df: pd.DataFrame) -> None:
    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    validate_schema(df)

    # ---------------------------------------------------------
    # 1. Standardize target name
    # ---------------------------------------------------------
    df = df.rename(
        columns={
            "default payment next month":
            "default_payment_next_month"
        }
    )

    # ---------------------------------------------------------
    # 2. Validate target
    # ---------------------------------------------------------
    valid_target_values = {0, 1}

    observed_target_values = set(
        df["default_payment_next_month"]
        .dropna()
        .unique()
    )

    invalid_targets = observed_target_values - valid_target_values

    if invalid_targets:
        raise ValueError(
            f"Invalid target values: {invalid_targets}"
        )

    # ---------------------------------------------------------
    # 3. Validate ID
    # ---------------------------------------------------------
    if df["ID"].isna().any():
        raise ValueError("ID contains missing values.")

    if df["ID"].duplicated().any():
        raise ValueError("Duplicate customer IDs detected.")

    # ---------------------------------------------------------
    # 4. Validate SEX
    # ---------------------------------------------------------
    invalid_sex = set(df["SEX"].unique()) - {1, 2}

    if invalid_sex:
        raise ValueError(
            f"Unexpected SEX values: {invalid_sex}"
        )

    # ---------------------------------------------------------
    # 5. Normalize EDUCATION
    #
    # 1 = graduate school
    # 2 = university
    # 3 = high school
    # 4 = other / unknown
    #
    # Dataset variants contain 0, 5 and 6.
    # We consolidate those rare/undocumented codes into 4.
    # ---------------------------------------------------------
    df["EDUCATION"] = df["EDUCATION"].replace({
        0: 4,
        5: 4,
        6: 4,
    })

    invalid_education = set(df["EDUCATION"].unique()) - {
        1, 2, 3, 4
    }

    if invalid_education:
        raise ValueError(
            f"Unexpected EDUCATION values: {invalid_education}"
        )

    # ---------------------------------------------------------
    # 6. Normalize MARRIAGE
    #
    # 0 is consolidated into category 3 = other / unknown.
    # ---------------------------------------------------------
    df["MARRIAGE"] = df["MARRIAGE"].replace({
        0: 3,
    })

    invalid_marriage = set(df["MARRIAGE"].unique()) - {
        1, 2, 3
    }

    if invalid_marriage:
        raise ValueError(
            f"Unexpected MARRIAGE values: {invalid_marriage}"
        )

    # ---------------------------------------------------------
    # 7. Missing-value check
    # ---------------------------------------------------------
    missing = df.isna().sum()

    if missing.sum() > 0:
        raise ValueError(
            "Missing values detected after cleaning:\n"
            f"{missing[missing > 0]}"
        )

    # ---------------------------------------------------------
    # 8. No automatic outlier deletion
    # 9. No automatic negative BILL_AMT deletion
    # 10. No automatic PAY_* recoding
    # 11. ID retained for lineage
    # ---------------------------------------------------------

    return df


def main() -> None:
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"Loading raw data: {RAW_FILE}")

    df_raw = load_raw_data()

    print(f"Raw shape: {df_raw.shape}")

    df_clean = clean_data(df_raw)

    print(f"Cleaned shape: {df_clean.shape}")

    print("\nEducation distribution after cleaning:")
    print(
        df_clean["EDUCATION"]
        .value_counts()
        .sort_index()
    )

    print("\nMarriage distribution after cleaning:")
    print(
        df_clean["MARRIAGE"]
        .value_counts()
        .sort_index()
    )

    df_clean.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nCleaned dataset saved to:\n"
        f"{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
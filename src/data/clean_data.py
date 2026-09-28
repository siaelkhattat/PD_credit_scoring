from pathlib import Path

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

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


# ============================================================
# RAW DATA STRUCTURE
# ============================================================

RAW_SHEET_NAME = "Data"
RAW_HEADER_ROW = 1  # Excel row 2 contains the real column names

EXPECTED_RAW_COLUMNS = [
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
]


# ============================================================
# CLEANED DATA COLUMN NAMES
# ============================================================

COLUMN_RENAME_MAP = {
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


TARGET_COLUMN = "default_payment_next_month"


# ============================================================
# LOAD RAW DATA
# ============================================================

def load_raw_data() -> pd.DataFrame:
    """
    Load the original UCI Excel dataset.

    The workbook has an extra row above the actual column names,
    therefore header=1 is required.
    """

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Raw dataset not found:\n{RAW_FILE}"
        )

    df = pd.read_excel(
        RAW_FILE,
        sheet_name=RAW_SHEET_NAME,
        header=RAW_HEADER_ROW,
    )

    return df


# ============================================================
# VALIDATION FUNCTIONS
# ============================================================

def validate_raw_schema(df: pd.DataFrame) -> None:
    """Validate that the raw workbook has the expected structure."""

    actual_columns = list(df.columns)

    if actual_columns != EXPECTED_RAW_COLUMNS:
        raise ValueError(
            "\nUnexpected raw dataset schema.\n\n"
            f"Expected columns:\n{EXPECTED_RAW_COLUMNS}\n\n"
            f"Actual columns:\n{actual_columns}"
        )


def validate_no_missing_values(df: pd.DataFrame) -> None:
    """Validate that the dataset contains no missing values."""

    missing = df.isna().sum()

    missing = missing[missing > 0]

    if not missing.empty:
        raise ValueError(
            "\nMissing values detected:\n"
            f"{missing.to_string()}"
        )


def validate_id(df: pd.DataFrame) -> None:
    """Validate the customer ID column."""

    if df["ID"].isna().any():
        raise ValueError("ID contains missing values.")

    if df["ID"].duplicated().any():
        duplicated_count = df["ID"].duplicated().sum()

        raise ValueError(
            f"Duplicate IDs detected: {duplicated_count}"
        )


def validate_target(df: pd.DataFrame) -> None:
    """Validate the binary default target."""

    valid_values = {0, 1}

    observed_values = set(
        df["default payment next month"].unique()
    )

    invalid_values = observed_values - valid_values

    if invalid_values:
        raise ValueError(
            "Invalid target values detected: "
            f"{sorted(invalid_values)}"
        )


def validate_sex(df: pd.DataFrame) -> None:
    """Validate SEX codes."""

    valid_values = {1, 2}

    observed_values = set(df["SEX"].unique())

    invalid_values = observed_values - valid_values

    if invalid_values:
        raise ValueError(
            f"Unexpected SEX values: {sorted(invalid_values)}"
        )


def validate_basic_numeric_ranges(df: pd.DataFrame) -> None:
    """
    Validate values for variables where obvious invalid values
    can be identified without modifying the data.
    """

    if (df["LIMIT_BAL"] <= 0).any():
        raise ValueError(
            "LIMIT_BAL contains non-positive values."
        )

    if (df["AGE"] <= 0).any():
        raise ValueError(
            "AGE contains non-positive values."
        )

    pay_amount_columns = [
        "PAY_AMT1",
        "PAY_AMT2",
        "PAY_AMT3",
        "PAY_AMT4",
        "PAY_AMT5",
        "PAY_AMT6",
    ]

    for column in pay_amount_columns:
        if (df[column] < 0).any():
            raise ValueError(
                f"{column} contains negative payment amounts."
            )


# ============================================================
# CLEANING
# ============================================================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply Cleaning V1.

    Cleaning V1 intentionally performs only conservative,
    justified transformations.

    Transformations:
        - standardize column names
        - EDUCATION: 0, 5, 6 -> 4
        - MARRIAGE: 0 -> 3

    Explicitly preserved:
        - PAY_* values
        - negative BILL_AMT* values
        - PAY_AMT* values
        - all rows
        - ID column
    """

    df_clean = df.copy()

    original_row_count = len(df_clean)

    # --------------------------------------------------------
    # RAW VALIDATION
    # --------------------------------------------------------

    validate_raw_schema(df_clean)
    validate_no_missing_values(df_clean)
    validate_id(df_clean)
    validate_target(df_clean)
    validate_sex(df_clean)
    validate_basic_numeric_ranges(df_clean)

    # --------------------------------------------------------
    # EDUCATION NORMALIZATION
    #
    # Documented main categories:
    #   1 = graduate school
    #   2 = university
    #   3 = high school
    #   4 = other
    #
    # Dataset contains additional codes 0, 5 and 6.
    # Cleaning V1 consolidates them into "other" (4).
    # --------------------------------------------------------

    education_before = df_clean["EDUCATION"].value_counts().sort_index()

    df_clean["EDUCATION"] = df_clean["EDUCATION"].replace({
        0: 4,
        5: 4,
        6: 4,
    })

    education_after = df_clean["EDUCATION"].value_counts().sort_index()

    # Final allowed categories
    allowed_education = {1, 2, 3, 4}

    invalid_education = (
        set(df_clean["EDUCATION"].unique())
        - allowed_education
    )

    if invalid_education:
        raise ValueError(
            "Unexpected EDUCATION values after cleaning: "
            f"{sorted(invalid_education)}"
        )

    # --------------------------------------------------------
    # MARRIAGE NORMALIZATION
    #
    # 1 = married
    # 2 = single
    # 3 = other
    #
    # Code 0 is consolidated into 3.
    # --------------------------------------------------------

    marriage_before = df_clean["MARRIAGE"].value_counts().sort_index()

    df_clean["MARRIAGE"] = df_clean["MARRIAGE"].replace({
        0: 3,
    })

    marriage_after = df_clean["MARRIAGE"].value_counts().sort_index()

    allowed_marriage = {1, 2, 3}

    invalid_marriage = (
        set(df_clean["MARRIAGE"].unique())
        - allowed_marriage
    )

    if invalid_marriage:
        raise ValueError(
            "Unexpected MARRIAGE values after cleaning: "
            f"{sorted(invalid_marriage)}"
        )

    # --------------------------------------------------------
    # RENAME COLUMNS
    # --------------------------------------------------------

    df_clean = df_clean.rename(
        columns=COLUMN_RENAME_MAP
    )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    if len(df_clean) != original_row_count:
        raise ValueError(
            "Cleaning unexpectedly changed the number of rows."
        )

    if df_clean.isna().sum().sum() != 0:
        raise ValueError(
            "Missing values appeared after cleaning."
        )

    if df_clean["id"].duplicated().any():
        raise ValueError(
            "Duplicate IDs appeared after cleaning."
        )

    if set(df_clean[TARGET_COLUMN].unique()) != {0, 1}:
        raise ValueError(
            "Target is no longer strictly binary after cleaning."
        )

    # Make sure PAY_* were not accidentally modified into
    # missing values or removed.
    pay_columns = [
        "pay_0",
        "pay_2",
        "pay_3",
        "pay_4",
        "pay_5",
        "pay_6",
    ]

    if df_clean[pay_columns].isna().any().any():
        raise ValueError(
            "PAY_* contains missing values after cleaning."
        )

    return df_clean, education_before, education_after, marriage_before, marriage_after


# ============================================================
# SAVE + REPORT
# ============================================================

def main() -> None:

    print("=" * 70)
    print("PD CREDIT SCORING - CLEANING V1")
    print("=" * 70)

    print(f"\nLoading raw dataset:")
    print(RAW_FILE)

    df_raw = load_raw_data()

    print(f"\nRaw shape: {df_raw.shape}")

    (
        df_clean,
        education_before,
        education_after,
        marriage_before,
        marriage_after,
    ) = clean_data(df_raw)

    # --------------------------------------------------------
    # CREATE OUTPUT DIRECTORY
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # SAVE CLEANED DATA
    # --------------------------------------------------------

    df_clean.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CLEANING SUMMARY")
    print("=" * 70)

    print(
        f"\nRows:\n"
        f"  Raw     : {len(df_raw):,}\n"
        f"  Cleaned : {len(df_clean):,}"
    )

    print(
        f"\nColumns:\n"
        f"  Raw     : {len(df_raw.columns)}\n"
        f"  Cleaned : {len(df_clean.columns)}"
    )

    print("\nMissing values:")
    print(
        f"  Raw     : {df_raw.isna().sum().sum()}"
    )
    print(
        f"  Cleaned : {df_clean.isna().sum().sum()}"
    )

    print("\nDuplicate rows:")
    print(
        f"  Raw     : {df_raw.duplicated().sum()}"
    )
    print(
        f"  Cleaned : {df_clean.duplicated().sum()}"
    )

    print("\nEDUCATION distribution:")
    print("\nBefore:")
    print(education_before)

    print("\nAfter:")
    print(education_after)

    print("\nMARRIAGE distribution:")
    print("\nBefore:")
    print(marriage_before)

    print("\nAfter:")
    print(marriage_after)

    print("\nTarget distribution:")
    print(
        df_clean[TARGET_COLUMN]
        .value_counts()
        .sort_index()
    )

    print("\nPAY_* special values preserved:")
    for column in [
        "pay_0",
        "pay_2",
        "pay_3",
        "pay_4",
        "pay_5",
        "pay_6",
    ]:
        print(
            f"  {column}: "
            f"{sorted(df_clean[column].unique())}"
        )

    print("\nNegative BILL_AMT values preserved:")
    bill_columns = [
        "bill_amt1",
        "bill_amt2",
        "bill_amt3",
        "bill_amt4",
        "bill_amt5",
        "bill_amt6",
    ]

    for column in bill_columns:
        count_negative = (df_clean[column] < 0).sum()

        print(
            f"  {column}: "
            f"{count_negative:,} negative values"
        )

    print("\nOutput:")
    print(OUTPUT_FILE)

    print("\nCleaning V1 completed successfully.")
    print("=" * 70)


if __name__ == "__main__":
    main()
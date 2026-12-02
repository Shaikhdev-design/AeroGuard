from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# AEROGUARD - DATA VALIDATION AND PREPROCESSING
# Dataset: NASA C-MAPSS FD001
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = RAW_DIR / "train_FD001.txt"
TEST_FILE = RAW_DIR / "test_FD001.txt"
RUL_FILE = RAW_DIR / "RUL_FD001.txt"

COLUMN_NAMES = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_dataset(file_path):
    """Load a whitespace-separated C-MAPSS file."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required dataset file not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES,
        engine="python"
    )

    return df


def validate_dataset(df, name):
    """Check basic structural and data-quality conditions."""

    report = {
        "dataset": name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "engine_count": int(df["engine_id"].nunique()),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_engine_cycles": int(
            df.duplicated(["engine_id", "cycle"]).sum()
        ),
        "minimum_cycle": int(df["cycle"].min()),
        "maximum_cycle": int(df["cycle"].max()),
        "all_numeric": bool(
            all(pd.api.types.is_numeric_dtype(dtype)
                for dtype in df.dtypes)
        ),
    }

    if report["columns"] != 26:
        raise ValueError(
            f"{name}: Expected 26 columns, got {report['columns']}"
        )

    if report["missing_values"] != 0:
        raise ValueError(f"{name}: Missing values detected")

    if report["duplicate_rows"] != 0:
        raise ValueError(f"{name}: Duplicate rows detected")

    if report["duplicate_engine_cycles"] != 0:
        raise ValueError(
            f"{name}: Duplicate engine-cycle combinations detected"
        )

    if not report["all_numeric"]:
        raise ValueError(f"{name}: Non-numeric columns detected")

    return report


def add_training_rul(train):
    """
    Training engines run until simulated failure.

    RUL = final engine cycle - current engine cycle.
    """

    train = train.copy()

    final_cycles = (
        train.groupby("engine_id")["cycle"]
        .max()
        .rename("engine_final_cycle")
    )

    train = train.join(final_cycles, on="engine_id")

    train["rul"] = (
        train["engine_final_cycle"] - train["cycle"]
    )

    train["rul_capped_125"] = train["rul"].clip(upper=125)

    return train


def add_test_rul(test, official_rul):
    """
    Official RUL file contains remaining cycles AFTER
    the final observed cycle of each test engine.

    Earlier-cycle RUL =
    official final RUL + final observed cycle - current cycle.
    """

    test = test.copy()

    if len(official_rul) != test["engine_id"].nunique():
        raise ValueError(
            "Number of official RUL labels does not match "
            "number of test engines."
        )

    final_cycles = (
        test.groupby("engine_id")["cycle"]
        .max()
        .rename("final_observed_cycle")
    )

    test = test.join(final_cycles, on="engine_id")

    test["official_final_rul"] = (
        test["engine_id"].map(
            dict(
                enumerate(official_rul.iloc[:, 0].tolist(), start=1)
            )
        )
    )

    test["rul"] = (
        test["official_final_rul"]
        + test["final_observed_cycle"]
        - test["cycle"]
    )

    test["rul_capped_125"] = test["rul"].clip(upper=125)

    return test


def main():

    print("\n" + "=" * 65)
    print("AEROGUARD - DATA VALIDATION & PREPROCESSING")
    print("=" * 65)

    # 1. Load data
    print("\n[1/6] Loading NASA C-MAPSS FD001 files...")

    train = load_dataset(TRAIN_FILE)
    test = load_dataset(TEST_FILE)

    official_rul = pd.read_csv(
        RUL_FILE,
        header=None,
        sep=r"\s+",
        engine="python"
    )

    print(f"Training shape: {train.shape}")
    print(f"Testing shape: {test.shape}")
    print(f"Official RUL labels: {len(official_rul)}")

    # 2. Validate data
    print("\n[2/6] Validating dataset quality...")

    train_report = validate_dataset(train, "Training")
    test_report = validate_dataset(test, "Testing")

    if len(official_rul.columns) != 1:
        raise ValueError("Official RUL file should contain one column.")

    if official_rul.isna().any().any():
        raise ValueError("Missing values found in official RUL file.")

    if (official_rul.iloc[:, 0] < 0).any():
        raise ValueError("Negative official RUL labels detected.")

    print("Training data validation: PASSED")
    print("Testing data validation: PASSED")
    print("Official RUL validation: PASSED")

    # 3. Generate training RUL
    print("\n[3/6] Generating training RUL labels...")

    train_labeled = add_training_rul(train)

    # 4. Generate test RUL
    print("\n[4/6] Generating test RUL labels...")

    test_labeled = add_test_rul(test, official_rul)

    # 5. Extract final observation for every test engine
    print("\n[5/6] Creating final-cycle benchmark dataset...")

    test_final = (
        test_labeled.sort_values(["engine_id", "cycle"])
        .groupby("engine_id", as_index=False)
        .tail(1)
        .sort_values("engine_id")
        .reset_index(drop=True)
    )

    # 6. Save processed datasets
    print("\n[6/6] Saving processed datasets...")

    train_path = PROCESSED_DIR / "train_fd001_labeled.csv"
    test_path = PROCESSED_DIR / "test_fd001_labeled.csv"
    final_path = PROCESSED_DIR / "test_fd001_final_cycles.csv"

    train_labeled.to_csv(train_path, index=False)
    test_labeled.to_csv(test_path, index=False)
    test_final.to_csv(final_path, index=False)

    report = {
        "dataset": "NASA C-MAPSS FD001",
        "training": train_report,
        "testing": test_report,
        "official_test_rul_labels": int(len(official_rul)),
        "processed_training_rows": int(len(train_labeled)),
        "processed_testing_rows": int(len(test_labeled)),
        "test_final_engine_rows": int(len(test_final)),
        "training_rul_min": int(train_labeled["rul"].min()),
        "training_rul_max": int(train_labeled["rul"].max()),
        "testing_rul_min": int(test_labeled["rul"].min()),
        "testing_rul_max": int(test_labeled["rul"].max()),
        "rul_formula_training": "engine final cycle - current cycle",
        "rul_formula_testing": (
            "official final RUL + final observed cycle - current cycle"
        ),
        "primary_target": "rul",
        "additional_target": "rul_capped_125",
        "status": "PASS"
    }

    report_path = PROCESSED_DIR / "data_validation_report.json"

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    # Final summary
    print("\n" + "=" * 65)
    print("AEROGUARD PREPROCESSING COMPLETED")
    print("=" * 65)

    print(f"\nTraining records: {len(train_labeled):,}")
    print(f"Testing records: {len(test_labeled):,}")
    print(f"Test engine final observations: {len(test_final):,}")

    print("\nTraining RUL distribution:")
    print(train_labeled["rul"].describe().round(2))

    print("\nTest RUL distribution:")
    print(test_final["rul"].describe().round(2))

    print("\nGenerated files:")

    for path in [train_path, test_path, final_path, report_path]:
        print(f"  {path.relative_to(ROOT)}")

    print("\nVALIDATION STATUS: PASS")


if __name__ == "__main__":
    main()

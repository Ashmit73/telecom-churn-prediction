import os

import pandas as pd
import pytest


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """
    20-row synthetic dataset shaped like the real Telco CSV - small enough
    to run in milliseconds, but with the same columns/dtypes/quirks
    (including a blank TotalCharges value) so tests exercise real code
    paths instead of a trivial toy schema.
    """
    n = 20
    data = {
        "customerID": [f"CUST{i:03d}" for i in range(n)],
        "gender": ["Male", "Female"] * (n // 2),
        "SeniorCitizen": [0, 1] * (n // 2),
        "Partner": ["Yes", "No"] * (n // 2),
        "Dependents": ["No", "Yes"] * (n // 2),
        "tenure": list(range(1, n + 1)),
        "PhoneService": ["Yes"] * n,
        "MultipleLines": ["No", "Yes"] * (n // 2),
        "InternetService": ["DSL", "Fiber optic"] * (n // 2),
        "OnlineSecurity": ["Yes", "No"] * (n // 2),
        "OnlineBackup": ["No", "Yes"] * (n // 2),
        "DeviceProtection": ["No", "Yes"] * (n // 2),
        "TechSupport": ["Yes", "No"] * (n // 2),
        "StreamingTV": ["No", "Yes"] * (n // 2),
        "StreamingMovies": ["Yes", "No"] * (n // 2),
        "Contract": ["Month-to-month", "Two year"] * (n // 2),
        "PaperlessBilling": ["Yes", "No"] * (n // 2),
        "PaymentMethod": ["Electronic check", "Mailed check"] * (n // 2),
        "MonthlyCharges": [50.0 + i for i in range(n)],
        # first row deliberately blank, like real zero-tenure customers -
        # this is the exact case _clean_total_charges exists to handle
        "TotalCharges": [""] + [str(500.0 + i * 10) for i in range(1, n)],
        "Churn": ["Yes", "No"] * (n // 2),
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_raw_csv(tmp_path, sample_raw_df) -> str:
    path = os.path.join(tmp_path, "raw.csv")
    sample_raw_df.to_csv(path, index=False)
    return path
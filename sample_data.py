"""Synthetic example for interface demonstration only; not real student data."""
import numpy as np
import pandas as pd
from model import CATEGORIES, TARGET


def demo_dataset(n=600, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        'Hours_Studied': rng.integers(5, 41, n),
        'Attendance': rng.integers(60, 101, n),
        'Sleep_Hours': rng.integers(4, 11, n),
        'Previous_Scores': rng.integers(50, 101, n),
        'Tutoring_Sessions': rng.integers(0, 7, n),
        'Physical_Activity': rng.integers(0, 6, n),
        **{c: rng.choice(values, n) for c, values in CATEGORIES.items()},
        'Gender': rng.choice(['Male', 'Female'], n),
        'Learning_Disabilities': rng.choice(['Yes', 'No'], n),
    })
    df[TARGET] = np.round(33 + .36 * df.Hours_Studied + .23 * df.Attendance
                          + .12 * df.Previous_Scores + .65 * df.Tutoring_Sessions
                          + df.Motivation_Level.map({'Low': -1, 'Medium': 0, 'High': 1})
                          + rng.normal(0, 3, n), 1)
    df.loc[rng.choice(n, max(1, n // 35), replace=False), 'Teacher_Quality'] = np.nan
    return df

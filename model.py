"""Data validation, leakage-safe training and independent what-if scenarios."""
from dataclasses import dataclass
from io import BytesIO

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

TARGET = 'Exam_Score'
NUMERIC = ['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Scores',
           'Tutoring_Sessions', 'Physical_Activity']
CATEGORIES = {
    'Parental_Involvement': ['Low', 'Medium', 'High'],
    'Access_to_Resources': ['Low', 'Medium', 'High'],
    'Extracurricular_Activities': ['No', 'Yes'],
    'Motivation_Level': ['Low', 'Medium', 'High'],
    'Internet_Access': ['No', 'Yes'],
    'Family_Income': ['Low', 'Medium', 'High'],
    'Teacher_Quality': ['Low', 'Medium', 'High'],
    'School_Type': ['Public', 'Private'],
    'Peer_Influence': ['Negative', 'Neutral', 'Positive'],
    'Parental_Education_Level': ['High School', 'College', 'Postgraduate'],
    'Distance_from_Home': ['Near', 'Moderate', 'Far'],
}
FEATURES = NUMERIC + list(CATEGORIES)
AUDIT_ONLY = ['Gender', 'Learning_Disabilities']
SEED = 42


def clean_features(df):
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(missing))
    result = df[FEATURES].copy()
    for c in NUMERIC:
        raw = result[c]
        numeric = pd.to_numeric(raw, errors='coerce')
        if (raw.notna() & (numeric.isna() | ~np.isfinite(numeric))).any():
            raise ValueError(f'{c}: non-numeric or infinite values found.')
        if (numeric.dropna() < 0).any():
            raise ValueError(f'{c}: negative values found.')
        if c in ('Attendance', 'Previous_Scores') and (numeric.dropna() > 100).any():
            raise ValueError(f'{c}: expected values between 0 and 100.')
        result[c] = numeric.astype(float)
    for c, choices in CATEGORIES.items():
        raw = result[c].astype('string').str.strip()
        lookup = {v.casefold(): v for v in choices}
        if c == 'Parental_Education_Level':
            lookup['undergraduate'] = 'College'
        normalized = raw.str.casefold().map(lookup)
        unknown = raw.notna() & raw.ne('') & normalized.isna()
        if unknown.any():
            raise ValueError(f'{c}: unknown categories: {", ".join(raw[unknown].unique()[:5])}')
        result[c] = normalized.astype(object).where(normalized.notna(), np.nan)
    return result


def read_csv(data):
    return pd.read_csv(BytesIO(data))


def prepare_dataset(raw):
    if TARGET not in raw:
        raise ValueError(f'Missing target column: {TARGET}')
    features = clean_features(raw)
    target = pd.to_numeric(raw[TARGET], errors='coerce')
    if (raw[TARGET].notna() & (target.isna() | ~np.isfinite(target))).any():
        raise ValueError('Exam_Score contains invalid numbers.')
    if (target.dropna() < 0).any():
        raise ValueError('Exam_Score must not be negative.')
    df = features.assign(**{TARGET: target})
    # Deduplicate the raw modeled profile + target, before splitting.
    df = df.dropna(subset=[TARGET]).drop_duplicates().reset_index(drop=True)
    if len(df) < 40:
        raise ValueError('At least 40 distinct labeled rows are required.')
    if df[TARGET].nunique() < 2:
        raise ValueError('Exam_Score must contain at least two distinct values.')
    if df[FEATURES].isna().all().any():
        raise ValueError('At least one feature is entirely missing.')
    return df


def build_pipeline(estimator):
    numeric = Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                        ('scale', StandardScaler())])
    categorical = Pipeline([('impute', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
                            ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    preprocessor = ColumnTransformer([('numeric', numeric, NUMERIC),
                                      ('categorical', categorical, list(CATEGORIES))])
    return Pipeline([('preprocess', preprocessor), ('regressor', estimator)])


@dataclass
class TrainingResult:
    model: Pipeline
    winner: str
    comparison: pd.DataFrame
    metrics: dict
    diagnostics: pd.DataFrame
    importance: pd.DataFrame
    train_size: int
    test_size: int
    bounds: dict
    defaults: dict


def train_models(df):
    x, y = df[FEATURES], df[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.20, random_state=SEED)
    models = {
        'Median baseline': DummyRegressor(strategy='median'),
        'Ridge regression': Ridge(alpha=1.0),
        'Random forest': RandomForestRegressor(n_estimators=150, min_samples_leaf=3,
                                               max_features=.85, random_state=SEED, n_jobs=1),
        'Gradient boosting': GradientBoostingRegressor(n_estimators=150, max_depth=3,
                                                       learning_rate=.05, random_state=SEED),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {'mae': 'neg_mean_absolute_error', 'rmse': 'neg_root_mean_squared_error', 'r2': 'r2'}
    rows = []
    # Prevent BLAS oversubscription; each CV fit computes all three metrics.
    with threadpool_limits(limits=1):
        for name, estimator in models.items():
            scores = cross_validate(build_pipeline(estimator), x_train, y_train,
                                    cv=cv, scoring=scoring, n_jobs=1, error_score='raise')
            rows.append({'Model': name, 'CV MAE': -scores['test_mae'].mean(),
                         'CV MAE SD': scores['test_mae'].std(),
                         'CV RMSE': -scores['test_rmse'].mean(), 'CV R²': scores['test_r2'].mean()})
        comparison = pd.DataFrame(rows).sort_values('CV MAE').reset_index(drop=True)
        winner = comparison.loc[0, 'Model']
        model = build_pipeline(models[winner]).fit(x_train, y_train)
        predictions = model.predict(x_test)
        # Raw-feature importance (not individual one-hot columns).
        importance = permutation_importance(model, x_test, y_test, scoring='neg_mean_absolute_error',
                                            n_repeats=5, random_state=SEED, n_jobs=1)
    metrics = {'MAE': mean_absolute_error(y_test, predictions),
               'RMSE': float(np.sqrt(mean_squared_error(y_test, predictions))),
               'R²': r2_score(y_test, predictions)}
    diagnostics = pd.DataFrame({'Actual': y_test.to_numpy(), 'Predicted': predictions})
    diagnostics['Residual'] = diagnostics['Actual'] - diagnostics['Predicted']
    importance_df = pd.DataFrame({'Feature': FEATURES, 'Importance': importance.importances_mean,
                                  'SD': importance.importances_std}).sort_values('Importance', ascending=False)
    bounds = {}
    defaults = {}
    for c in NUMERIC:
        values = x_train[c].dropna()
        if values.empty:
            raise ValueError(f'{c} has no observed training values.')
        bounds[c] = (float(values.min()), float(values.max()))
        defaults[c] = float(values.median())
    for c in CATEGORIES:
        mode = x_train[c].mode()
        defaults[c] = mode.iloc[0] if not mode.empty else CATEGORIES[c][0]
    return TrainingResult(model, winner, comparison, metrics, diagnostics, importance_df,
                          len(x_train), len(x_test), bounds, defaults)


def predict(result, df):
    return result.model.predict(clean_features(df))


def scenarios(result, profile):
    """Change exactly one input per scenario; never mutate the original profile."""
    base = float(predict(result, pd.DataFrame([profile]))[0])
    options = [('Hours_Studied', 5, 'Study time +5'), ('Attendance', 5, 'Attendance +5 pp'),
               ('Tutoring_Sessions', 1, 'Tutoring +1'), ('Sleep_Hours', 1, 'Sleep +1 hour'),
               ('Physical_Activity', 1, 'Physical activity +1')]
    candidates = []
    for feature, delta, label in options:
        old = float(profile[feature])
        new = min(old + delta, result.bounds[feature][1])
        if new > old:
            candidates.append((label, feature, new))
    motivation = CATEGORIES['Motivation_Level']
    if profile['Motivation_Level'] in motivation[:-1]:
        candidates.append(('Motivation +1 level', 'Motivation_Level',
                           motivation[motivation.index(profile['Motivation_Level']) + 1]))
    if not candidates:
        return pd.DataFrame(columns=['Scenario', 'Change', 'Predicted', 'Delta'])
    variants = [dict(profile, **{feature: value}) for _, feature, value in candidates]
    estimates = predict(result, pd.DataFrame(variants))
    return pd.DataFrame([{'Scenario': label, 'Change': f'{profile[feature]} → {value}',
                          'Predicted': float(estimate), 'Delta': float(estimate - base)}
                         for (label, feature, value), estimate in zip(candidates, estimates)]
                        ).sort_values('Delta', ascending=False, ignore_index=True)

"""EduPredict AI — interactive local Streamlit dashboard."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import (AUDIT_ONLY, CATEGORIES, FEATURES, NUMERIC, TARGET,
                   clean_features, predict, prepare_dataset, read_csv, scenarios, train_models)
from sample_data import demo_dataset

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='EduPredict AI | Student Analytics', page_icon='📘',
                   layout='wide', initial_sidebar_state='expanded')
NAVY, BLUE, TEAL, MUTED = '#172D4B', '#376CE8', '#0D9488', '#687A92'

st.markdown('''<style>
.block-container {max-width: 1280px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid #E1E8F0;}
[data-testid="stMetric"] {background: white; border: 1px solid #E1E8F0;
 border-radius: 15px; padding: 18px 19px; box-shadow: 0 3px 14px #172d4b08;}
[data-testid="stMetricLabel"] {color: #50627A;}
[data-testid="stMetricValue"] {color: #172D4B; font-weight: 650;}
[data-testid="stDataFrame"] {border-radius: 10px;}
.hero {background: linear-gradient(115deg,#152b4b 0%,#244e85 75%,#246e8d 100%);
 color: #fff; padding: 28px 32px; border-radius: 19px; margin-bottom: 22px;}
.hero .eyebrow {color: #b7d5f5; font-size: .73rem; letter-spacing: .15em; font-weight: 700;}
.hero h1 {font-size: clamp(1.7rem,3vw,2.4rem); line-height: 1.17; color: white; margin: 8px 0; padding:0;}
.hero p {color: #e0eafa; font-size: .99rem; margin: 0;}
.brand {color:#172d4b;font-size:1.55rem;font-weight:750;letter-spacing:-.05em;}
.brand span {color:#376ce8;}.subtle {color:#687a92;font-size:.83rem;}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {font-weight:650; border-radius:9px;}
</style>''', unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">EDUPREDICT / INTELLIGENCE WORKSPACE</div>'
                f'<h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def label(column):
    return column.replace('_', ' ')


def style(fig, height=355):
    fig.update_layout(template='plotly_white', height=height,
                      margin=dict(l=12, r=16, t=42, b=16),
                      paper_bgcolor='#ffffff', plot_bgcolor='#ffffff',
                      font=dict(color=NAVY, family='Arial'),
                      title_font=dict(size=17), legend_title_text='',
                      hoverlabel=dict(bgcolor=NAVY, font_color='white'))
    fig.update_xaxes(gridcolor='#E8EDF4', zerolinecolor='#DCE4EF')
    fig.update_yaxes(gridcolor='#E8EDF4', zerolinecolor='#DCE4EF')
    return fig


def chart(fig, height=355):
    st.plotly_chart(style(fig, height), use_container_width=True,
                    config={'displaylogo': False, 'modeBarButtonsToRemove': ['select2d', 'lasso2d']})


@st.cache_data(show_spinner=False, max_entries=4)
def cached_training(df):
    return train_models(df)


@st.cache_data(show_spinner=False, max_entries=4)
def cached_dataset(data):
    raw = read_csv(data)
    return raw, prepare_dataset(raw)


with st.sidebar:
    st.markdown('<div class="brand">EduPredict<span> AI</span></div><div class="subtle">STUDENT PERFORMANCE ANALYTICS</div>',
                unsafe_allow_html=True)
    st.divider()
    page = st.radio('WORKSPACE', ['Overview', 'Data explorer', 'Model laboratory',
                                 'Student prediction', 'Batch prediction'])
    st.divider()
    st.caption('DATA SOURCE')
    uploaded = st.file_uploader('Upload your training CSV', type=['csv'], key='training_csv')
    use_demo = st.checkbox('Use synthetic demo data', value=False)
    st.caption('Local computation · Reproducible ML')
    st.caption('Research prototype, not a tool for grading, admissions or student decisions.')

paths = [ROOT / 'data' / 'StudentPerformanceFactors.csv',
         ROOT / 'data' / 'StudentPerformanceFactors (1).csv',
         ROOT / 'StudentPerformanceFactors.csv', ROOT / 'StudentPerformanceFactors (1).csv']
local = next((p for p in paths if p.exists()), None)
try:
    if use_demo or (uploaded is None and local is None):
        raw = demo_dataset()
        df = prepare_dataset(raw)
        source = 'Synthetic demonstration dataset'
        demo = True
    else:
        data = uploaded.getvalue() if uploaded is not None else local.read_bytes()
        raw, df = cached_dataset(data)
        source = uploaded.name if uploaded is not None else local.name
        demo = False
except (ValueError, OSError, UnicodeError, pd.errors.ParserError) as error:
    st.error(f'Cannot load the dataset: {error}')
    st.info('Upload a CSV with the original StudentPerformanceFactors columns and Exam_Score.')
    st.stop()

with st.sidebar:
    st.success(f'{len(df):,} usable rows loaded')
    st.caption(source)
    if demo:
        st.warning('Synthetic data — illustrative results only.')

if demo:
    st.info('DEMO MODE · All displayed results use generated data, not real students. Upload your CSV to replace it, or untick demo mode if a local dataset exists.')

if page == 'Overview':
    hero('Understand what drives performance', 'Explore academic patterns, evaluate machine learning and simulate student profiles.')
    a, b, c, d = st.columns(4)
    a.metric('Student records', f'{len(df):,}')
    b.metric('Mean exam score', f'{df[TARGET].mean():.1f}')
    c.metric('Mean attendance', f'{df.Attendance.mean():.1f}%')
    d.metric('Modeled features', str(len(FEATURES)))
    st.markdown('### Performance at a glance')
    left, right = st.columns(2)
    with left:
        chart(px.histogram(df, x=TARGET, nbins=28, title='Exam score distribution',
                           color_discrete_sequence=[BLUE], labels={TARGET:'Exam score'}))
    with right:
        valid = df[['Hours_Studied', TARGET]].dropna()
        fig = px.scatter(valid, x='Hours_Studied', y=TARGET, opacity=.35,
                         title='Study time vs. exam score', color_discrete_sequence=[TEAL],
                         labels={'Hours_Studied':'Hours studied', TARGET:'Exam score'})
        if valid.Hours_Studied.nunique() > 1:
            slope, offset = np.polyfit(valid.Hours_Studied, valid[TARGET], 1)
            line_x = np.array([valid.Hours_Studied.min(), valid.Hours_Studied.max()])
            fig.add_scatter(x=line_x, y=slope*line_x+offset, mode='lines', name='Linear trend',
                            line=dict(color=NAVY, width=3))
        chart(fig)
    st.markdown('### Dataset quality')
    q1, q2, q3 = st.columns(3)
    q1.metric('Source rows', f'{len(raw):,}')
    q2.metric('Missing feature cells', f'{int(df[FEATURES].isna().sum().sum()):,}')
    q3.metric('Rows removed', f'{len(raw)-len(df):,}')
    st.caption('Rows with missing targets and duplicate modeled profiles with identical targets are removed. Missing predictors are imputed inside the training pipeline.')
    st.markdown('### Next steps')
    st.write('Use **Data explorer** for relationships and filters, **Model laboratory** for held-out evaluation, or **Student prediction** for an interactive what-if analysis.')

elif page == 'Data explorer':
    hero('Explore the evidence', 'Filter records and inspect distributions, correlations and data quality.')
    low, high = float(df[TARGET].min()), float(df[TARGET].max())
    start, end = st.slider('Exam score range', low, high, (low, high))
    subset = df[df[TARGET].between(start, end)]
    st.caption(f'{len(subset):,} of {len(df):,} records match the filter.')
    if subset.empty:
        st.warning('No matching records. Expand the score range.')
        st.stop()
    a,b = st.columns(2)
    with a:
        numeric = st.selectbox('Numerical feature', NUMERIC, format_func=label)
        chart(px.scatter(subset, x=numeric, y=TARGET, opacity=.4,
                         title=f'{label(numeric)} vs. exam score', color_discrete_sequence=[BLUE],
                         labels={numeric:label(numeric), TARGET:'Exam score'}))
    with b:
        categorical = st.selectbox('Categorical feature', list(CATEGORIES), format_func=label)
        chart(px.box(subset, x=categorical, y=TARGET, points='outliers',
                     title=f'Scores by {label(categorical).lower()}', color_discrete_sequence=[TEAL],
                     labels={categorical:label(categorical), TARGET:'Exam score'}))
    st.markdown('### Score threshold analysis')
    threshold = st.slider('Score threshold (not an official pass mark)', low, high,
                          float(np.clip(75, low, high)))
    grouped = subset.assign(Group=np.where(subset[TARGET] >= threshold, 'At / above threshold', 'Below threshold'))
    chart(px.histogram(grouped, x='Hours_Studied', color='Group', barmode='overlay', opacity=.65,
                       histnorm='probability density', nbins=25, color_discrete_sequence=[TEAL, BLUE],
                       title='Study time by score threshold', labels={'Hours_Studied':'Hours studied'}))
    corr = subset[NUMERIC + [TARGET]].corr()
    corr.index = corr.columns = [label(c) for c in corr.columns]
    heatmap = go.Figure(go.Heatmap(z=corr.to_numpy(), x=corr.columns, y=corr.index,
                                  zmin=-1,zmax=1, colorscale='RdBu', reversescale=True,
                                  text=np.round(corr.to_numpy(),2), texttemplate='%{text}'))
    heatmap.update_layout(title='Pearson correlation · numerical features')
    chart(heatmap, 460)
    st.caption('Correlation does not establish causation; filters may introduce selection effects.')
    with st.expander('Missing values and descriptive statistics'):
        missing = df[FEATURES].isna().sum().rename('Missing').to_frame()
        missing['Percent'] = (missing.Missing / len(df) * 100).round(2)
        st.dataframe(missing, use_container_width=True)
        st.dataframe(subset[NUMERIC + [TARGET]].describe().round(2), use_container_width=True)
    st.markdown('### Filtered data')
    st.dataframe(subset, use_container_width=True, hide_index=True)
    st.download_button('Download filtered CSV', subset.to_csv(index=False).encode(), 'filtered_students.csv', 'text/csv')

else:
    try:
        with st.spinner('Training and evaluating models (cached for this dataset)…'):
            result = cached_training(df)
    except (ValueError, RuntimeError) as error:
        st.error(f'Model training failed: {error}')
        st.stop()

    if page == 'Model laboratory':
        hero('Measure model performance', 'Compare regressors with cross-validation and inspect the untouched test split.')
        st.success(f'Selected model: {result.winner} · lowest mean validation MAE')
        a,b,c,d = st.columns(4)
        a.metric('Test MAE', f'{result.metrics["MAE"]:.2f} pts')
        b.metric('Test RMSE', f'{result.metrics["RMSE"]:.2f} pts')
        c.metric('Test R²', f'{result.metrics["R²"]:.3f}')
        d.metric('Test records', f'{result.test_size:,}')
        st.caption(f'{result.train_size:,} training records · {result.test_size:,} held-out records · 5-fold cross-validation · seed 42. MAE and RMSE: lower is better; R² can be negative.')
        st.markdown('### Model comparison')
        st.dataframe(result.comparison.round(3), use_container_width=True, hide_index=True)
        fig = px.bar(result.comparison, x='CV MAE', y='Model', orientation='h', error_x='CV MAE SD',
                     color='Model', color_discrete_map={m: TEAL if m == result.winner else BLUE for m in result.comparison.Model},
                     title='Cross-validation error · lower is better')
        fig.update_layout(showlegend=False, yaxis=dict(autorange='reversed'))
        chart(fig, 310)
        a,b = st.columns(2)
        with a:
            diag = result.diagnostics
            fig = px.scatter(diag, x='Actual', y='Predicted', opacity=.5,
                             title='Actual vs. predicted (test set)', color_discrete_sequence=[BLUE])
            lo,hi = diag[['Actual','Predicted']].min().min(), diag[['Actual','Predicted']].max().max()
            fig.add_scatter(x=[lo,hi], y=[lo,hi], mode='lines', name='Perfect prediction', line=dict(dash='dash', color=TEAL))
            chart(fig)
        with b:
            fig = px.scatter(diag, x='Predicted', y='Residual', opacity=.45,
                             title='Residuals (actual − predicted)', color_discrete_sequence=[TEAL])
            fig.add_hline(y=0, line_dash='dash', line_color=NAVY)
            chart(fig)
        st.markdown('### Feature importance')
        imp = result.importance.head(12).sort_values('Importance')
        chart(px.bar(imp, x='Importance', y='Feature', orientation='h', error_x='SD',
                     title='Permutation importance · held-out test data', color_discrete_sequence=[BLUE]), 440)
        st.caption('Importance measures the change in MAE after shuffling a feature. Negative values are possible; this is not a causal explanation.')
        st.download_button('Download test predictions', result.diagnostics.to_csv(index=False).encode(), 'test_predictions.csv', 'text/csv')
        st.caption('Gender and Learning_Disabilities are excluded from model inputs. This does not guarantee fairness; other variables may be proxies.')

    elif page == 'Student prediction':
        hero('Predict a student profile', 'Build a profile, estimate an exam score and compare independent what-if scenarios.')
        st.caption(f'Active model: {result.winner} · numeric inputs are limited to observed training ranges.')
        profile = {}
        with st.form('student_profile'):
            st.markdown('#### Academic and lifestyle indicators')
            cols = st.columns(3)
            for i, feature in enumerate(NUMERIC):
                lo,hi = result.bounds[feature]
                with cols[i % 3]:
                    if lo == hi:
                        profile[feature] = st.number_input(label(feature), value=lo, disabled=True, key=feature)
                    else:
                        profile[feature] = st.number_input(label(feature), min_value=lo, max_value=hi,
                                                            value=result.defaults[feature], step=1.0, key=feature)
            st.markdown('#### Learning environment')
            cols = st.columns(3)
            for i, (feature, choices) in enumerate(CATEGORIES.items()):
                with cols[i % 3]:
                    profile[feature] = st.selectbox(label(feature), choices,
                                                    index=choices.index(result.defaults[feature]), key=feature)
            submitted = st.form_submit_button('Generate prediction', type='primary', use_container_width=True)
        if submitted:
            score = float(predict(result, pd.DataFrame([profile]))[0])
            st.markdown('### Prediction result')
            a,b,c = st.columns(3)
            a.metric('Estimated exam score', f'{score:.1f} pts')
            b.metric('Dataset mean score', f'{df[TARGET].mean():.1f} pts')
            c.metric('Typical test error (MAE)', f'{result.metrics["MAE"]:.2f} pts')
            st.caption('This is a point estimate, not a grade guarantee. MAE is an average test error, not a personal prediction interval.')
            st.markdown('### What-if simulator')
            options = scenarios(result, profile)
            if options.empty:
                st.info('No supported upward changes are available within the observed ranges.')
            else:
                st.dataframe(options.round(2), hide_index=True, use_container_width=True)
                fig = px.bar(options.sort_values('Delta'), x='Delta', y='Scenario', orientation='h',
                             color=options.sort_values('Delta').Delta.ge(0).map({True:'Non-negative',False:'Negative'}),
                             color_discrete_map={'Non-negative':TEAL,'Negative':'#C7775E'},
                             title='Predicted change from current profile (points)')
                chart(fig, 340)
                st.caption('Each scenario changes just one variable and is capped at observed training maxima. These are associations learned by the model, not causal advice or guaranteed improvement.')

    else:
        hero('Score a batch of profiles', 'Upload a CSV, estimate scores in one step and export results.')
        st.caption('The training dataset is unchanged. The batch file needs the modeled input columns, but not Exam_Score.')
        template = pd.DataFrame([result.defaults], columns=FEATURES)
        st.download_button('Download CSV template', template.to_csv(index=False).encode(), 'student_template.csv', 'text/csv')
        batch = st.file_uploader('Upload prediction CSV', type=['csv'], key='prediction_csv')
        if batch is not None:
            try:
                new = read_csv(batch.getvalue())
                clean = clean_features(new)
                if clean.empty:
                    raise ValueError('The CSV is empty.')
                outside = pd.DataFrame({f: ~clean[f].between(*result.bounds[f]) & clean[f].notna() for f in NUMERIC})
                if outside.any(axis=None):
                    st.warning(f'{int(outside.any(axis=1).sum()):,} rows contain numerical inputs outside the training ranges. Their estimates may be unreliable.')
                estimates = predict(result, clean)
                output = clean.assign(Predicted_Exam_Score=np.round(estimates, 3))
                a,b = st.columns(2)
                a.metric('Profiles scored', f'{len(output):,}')
                b.metric('Mean estimated score', f'{estimates.mean():.1f}')
                st.dataframe(output, hide_index=True, use_container_width=True)
                st.download_button('Download predictions', output.to_csv(index=False).encode(), 'batch_predictions.csv', 'text/csv', type='primary')
            except (ValueError, UnicodeError, pd.errors.ParserError) as error:
                st.error(f'Cannot score this CSV: {error}')
        else:
            st.info('Download the template or upload a file with the same feature columns.')

st.divider()
st.caption('EDUPREDICT AI  /  Python · scikit-learn · Streamlit · Plotly  /  Educational research prototype')

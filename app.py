"""Tourism Experience Analytics - Streamlit app.

Run locally:  streamlit run app.py
Needs (in the same folder): clf_model.joblib, reg_model.joblib, bundle.joblib, dashboard_data.csv
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).parent
MONTHS = ['January', 'February', 'March', 'April', 'May', 'June',
          'July', 'August', 'September', 'October', 'November', 'December']

st.set_page_config(page_title='Tourism Experience Analytics', page_icon='🌴', layout='wide')


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_artifacts():
    clf = joblib.load(BASE / 'clf_model.joblib')
    reg = joblib.load(BASE / 'reg_model.joblib')
    bundle = joblib.load(BASE / 'bundle.joblib')
    return clf, reg, bundle


@st.cache_data
def load_dashboard_data():
    return pd.read_csv(BASE / 'dashboard_data.csv')


clf, reg, B = load_artifacts()
data = load_dashboard_data()
geo, attr = B['geo'], B['attr']
class_names = B['class_names']


# ---------------------------------------------------------------- recommenders
def minmax(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


def recommend_for_segment(continent, visit_mode, top_n=5, min_visits=30):
    """Cold-start recommender: weighted rating + popularity inside the user's segment."""
    seg = data[(data['Continent'] == continent) & (data['VisitModeName'] == visit_mode)]
    g = (seg.groupby(['Attraction', 'AttractionType', 'AttractionCity'])
            .agg(Visits=('Rating', 'count'), AvgRating=('Rating', 'mean')).reset_index())
    if (g['Visits'] >= min_visits).sum() >= top_n:
        g = g[g['Visits'] >= min_visits]
    m, c = g['Visits'].median(), g['AvgRating'].mean()
    g['Score'] = g['Visits'] / (g['Visits'] + m) * g['AvgRating'] + m / (g['Visits'] + m) * c
    return g.sort_values('Score', ascending=False).head(top_n).round(2).reset_index(drop=True)


def recommend_for_user(user_id, top_n=5, w_cf=0.6):
    """Hybrid: SVD predicted rating + content similarity to attractions the user liked."""
    users = B['users']
    pos = np.where(users == user_id)[0]
    if len(pos) == 0:
        return None
    u = pos[0]
    R, pred, sim = B['R_full'], B['pred_full'], B['content_sim']
    visited, liked = R[u] > 0, R[u] >= 4
    content = sim[:, liked].mean(axis=1) if liked.any() else np.zeros(R.shape[1])
    score = w_cf * minmax(pred[u]) + (1 - w_cf) * minmax(content)
    score[visited] = -1
    top = np.argsort(score)[::-1][:top_n]
    out = B['item_info'].iloc[top][['Attraction', 'AttractionType', 'AttractionCity']].copy()
    out['PredictedRating'] = pred[u][top].round(2)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- layout
st.title('🌴 Tourism Experience Analytics')
st.caption('Visit-mode prediction, rating prediction and personalised attraction recommendations (Bali, Malang, Yogyakarta).')

tab1, tab2, tab3 = st.tabs(['Predict & Recommend', 'Existing User', 'Dashboard'])

# ---------------------------------------------------------------- tab 1
with tab1:
    c1, c2, c3 = st.columns(3)
    continent = c1.selectbox('Your continent', sorted(geo['Continent'].unique()))
    countries = sorted(geo.loc[geo['Continent'] == continent, 'Country'].unique())
    country = c2.selectbox('Your country', countries)
    attraction = c3.selectbox('Attraction you plan to visit', sorted(attr['Attraction']))

    c4, c5, c6 = st.columns(3)
    month = c4.selectbox('Visit month', MONTHS, index=6)
    year = c5.selectbox('Visit year', list(range(2013, 2023)), index=9)
    preferred = c6.selectbox('Preferred visit mode', ['Let the model predict'] + class_names)

    with st.expander('Past visits (optional): how many earlier trips did you take in each mode?'):
        cols = st.columns(5)
        prev = {m: cols[i].number_input(m, min_value=0, max_value=20, value=0, key=f'prev_{m}')
                for i, m in enumerate(class_names)}

    if st.button('Get predictions', type='primary'):
        g = geo[(geo['Continent'] == continent) & (geo['Country'] == country)].iloc[0]
        a = attr[attr['Attraction'] == attraction].iloc[0]

        row = {'ContinentId': g['ContinentId'], 'RegionId': g['RegionId'], 'CountryId': g['CountryId'],
               'AttractionId': a['AttractionId'], 'AttractionTypeId': a['AttractionTypeId'],
               'AttractionCityId': a['AttractionCityId'], 'VisitYear': year,
               'VisitMonth': MONTHS.index(month) + 1, 'AttrVisitCount': a['AttrVisitCount'],
               'UserOtherVisits': sum(prev.values())}
        row.update({f'Prev_{m}': v for m, v in prev.items()})
        X = pd.DataFrame([row])[B['clf_features']]

        proba = clf.predict_proba(X)[0]
        predicted = class_names[int(np.argmax(proba))]
        mode_used = predicted if preferred == 'Let the model predict' else preferred

        # rating prediction for the chosen attraction and visit mode
        rrow = {**row, 'VisitMode': class_names.index(mode_used) + 1,
                'AttrAvgRating': a['AttrAvgRating'], 'TypeAvgRating': a['TypeAvgRating']}
        rating = float(np.clip(reg.predict(pd.DataFrame([rrow])[B['reg_features']])[0], 1, 5))

        m1, m2, m3 = st.columns(3)
        m1.metric('Predicted visit mode', predicted)
        m2.metric('Expected rating for this attraction', f'{rating:.2f} / 5')
        m3.metric('Recommendations based on mode', mode_used)

        prob_df = pd.DataFrame({'Visit mode': class_names, 'Probability': proba})
        fig = px.bar(prob_df, x='Visit mode', y='Probability', text=prob_df['Probability'].map('{:.0%}'.format),
                     title='Visit mode probabilities')
        st.plotly_chart(fig, width='stretch')

        st.subheader(f'Top attractions for {mode_used} travellers from {continent}')
        st.dataframe(recommend_for_segment(continent, mode_used), width='stretch', hide_index=True)

# ---------------------------------------------------------------- tab 2
with tab2:
    st.write('Enter a User ID from the dataset to get hybrid (collaborative + content-based) recommendations.')
    uid = st.number_input('User ID', min_value=0, value=26271, step=1)
    if st.button('Recommend for this user'):
        recs = recommend_for_user(int(uid))
        if recs is None:
            st.warning('User ID not found. Use the Predict & Recommend tab for new users.')
        else:
            hist = data[data['UserId'] == int(uid)][['Attraction', 'AttractionType', 'Rating', 'VisitYear', 'VisitModeName']]
            st.subheader('Visit history')
            st.dataframe(hist, width='stretch', hide_index=True)
            st.subheader('Recommended next attractions')
            st.dataframe(recs, width='stretch', hide_index=True)

# ---------------------------------------------------------------- tab 3
with tab3:
    conts = st.multiselect('Filter by user continent', sorted(data['Continent'].unique()),
                           default=sorted(data['Continent'].unique()))
    d = data[data['Continent'].isin(conts)]
    if d.empty:
        st.info('Select at least one continent.')
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric('Visits', f'{len(d):,}')
        k2.metric('Unique users', f'{d["UserId"].nunique():,}')
        k3.metric('Average rating', f'{d["Rating"].mean():.2f}')

        r1a, r1b = st.columns(2)
        top_attr = d['Attraction'].value_counts().head(10).sort_values().reset_index()
        top_attr.columns = ['Attraction', 'Visits']
        r1a.plotly_chart(px.bar(top_attr, x='Visits', y='Attraction', orientation='h',
                                title='Top 10 attractions by visits'), width='stretch')
        by_type = d.groupby('AttractionType')['Rating'].mean().sort_values().reset_index()
        r1b.plotly_chart(px.bar(by_type, x='Rating', y='AttractionType', orientation='h',
                                title='Average rating by attraction type'), width='stretch')

        r2a, r2b = st.columns(2)
        top_c = d[d['Country'] != 'Unknown']['Country'].value_counts().head(10).sort_values().reset_index()
        top_c.columns = ['Country', 'Visits']
        r2a.plotly_chart(px.bar(top_c, x='Visits', y='Country', orientation='h',
                                title='Top 10 source countries'), width='stretch')
        seg = pd.crosstab(d['Continent'], d['VisitModeName'], normalize='index').reset_index().melt(
            id_vars='Continent', var_name='Visit mode', value_name='Share')
        r2b.plotly_chart(px.bar(seg, x='Continent', y='Share', color='Visit mode',
                                title='User segments: visit mode share by continent'), width='stretch')

        yearly = d.groupby('VisitYear').size().reset_index(name='Visits')
        st.plotly_chart(px.line(yearly, x='VisitYear', y='Visits', markers=True,
                                title='Visits per year'), width='stretch')

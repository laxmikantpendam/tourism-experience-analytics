"""Tourism Experience Analytics - Streamlit app.

Run locally:  streamlit run app.py
Needs (in the same folder): clf_model.joblib, reg_model.joblib, bundle.joblib, dashboard_data.csv
"""
import base64
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

BASE = Path(__file__).parent
MONTHS = ['January', 'February', 'March', 'April', 'May', 'June',
          'July', 'August', 'September', 'October', 'November', 'December']

st.set_page_config(page_title='Tourism Experience Analytics', page_icon='🌴', layout='wide')

# ---------------------------------------------------------------- look & feel
IMG_DIR = BASE / 'images'
PALETTE = ['#0F766E', '#F97316', '#14B8A6', '#FBBF24', '#0EA5E9', '#EF4444', '#8B5CF6']
px.defaults.template = 'plotly_white'
px.defaults.color_discrete_sequence = PALETTE

TYPE_EMOJI = {
    'Ancient Ruins': '🏺', 'Ballets': '🎭', 'Beaches': '🏖️', 'Caverns & Caves': '🕳️',
    'Flea & Street Markets': '🛍️', 'Historic Sites': '🏰', 'History Museums': '🏛️',
    'National Parks': '🌳', 'Nature & Wildlife Areas': '🐒', 'Neighborhoods': '🏘️',
    'Points of Interest & Landmarks': '📍', 'Religious Sites': '🛕', 'Spas': '💆',
    'Speciality Museums': '🖼️', 'Volcanos': '🌋', 'Water Parks': '🌊', 'Waterfalls': '💦',
}


def slug(name):
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')


# Photo file names as downloaded from Pexels (attraction slug -> file inside the images folder)
IMAGE_FILES = {
    'sacred-monkey-forest-sanctuary': 'pexels-alshreef-32882573.jpg',
    'waterbom-bali': 'pexels-efrem-efre-2786187-17481564.jpg',
    'tegalalang-rice-terrace': 'pexels-efrem-efre-2786187-38578757.jpg',
    'uluwatu-temple': 'pexels-helen1-20411465.jpg',
    'tanah-lot-temple': 'pexels-jasinto-shabani-1609538378-40367358.jpg',
    'sanur-beach': 'pexels-shubham-jana-10955697-15347824.jpg',
    'seminyak-beach': 'pexels-vishpix-25583865.jpg',
}


def find_image(stem):
    """Return the photo for a slug (via IMAGE_FILES, or images/<slug>.jpg|png|webp), else None."""
    if stem in IMAGE_FILES and (IMG_DIR / IMAGE_FILES[stem]).exists():
        return IMG_DIR / IMAGE_FILES[stem]
    for ext in ('jpg', 'jpeg', 'png', 'webp'):
        p = IMG_DIR / f'{stem}.{ext}'
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner=False)
def load_card_image(path_str, max_w=800):
    """Centre-crop to 4:3 and shrink, so large photos load fast and all cards look the same."""
    im = Image.open(path_str).convert('RGB')
    w, h = im.size
    target = 4 / 3
    if w / h > target:
        new_w = int(h * target)
        left = (w - new_w) // 2
        im = im.crop((left, 0, left + new_w, h))
    else:
        new_h = int(w / target)
        top = (h - new_h) // 2
        im = im.crop((0, top, w, top + new_h))
    if im.width > max_w:
        im = im.resize((max_w, int(max_w * 3 / 4)))
    return im


def hero_background():
    p = find_image('hero')
    if p is None:
        return 'linear-gradient(120deg, #0F766E 0%, #14B8A6 45%, #F97316 100%)'
    mime = 'image/png' if p.suffix == '.png' else 'image/jpeg'
    b64 = base64.b64encode(p.read_bytes()).decode()
    return ('linear-gradient(rgba(6,60,56,0.55), rgba(6,60,56,0.55)), '
            f'url(data:{mime};base64,{b64}) center/cover')


st.markdown(f"""
<style>
.stApp {{ background: linear-gradient(180deg, #F0FDFA 0%, #FFFFFF 40%); }}
.hero {{ background: {hero_background()}; border-radius: 18px; padding: 42px 36px;
        color: white; margin-bottom: 18px; box-shadow: 0 6px 20px rgba(15,118,110,.25); }}
.hero h1 {{ color: white; margin: 0; font-size: 2.4rem; }}
.hero p {{ margin: 6px 0 0; font-size: 1.05rem; opacity: .95; }}
[data-testid="stMetric"] {{ background: white; border: 1px solid #CCFBF1; border-left: 6px solid #F97316;
        border-radius: 12px; padding: 14px 16px; box-shadow: 0 2px 8px rgba(0,0,0,.06); }}
div.stButton > button {{ background: #0F766E; color: white; border: none; border-radius: 10px;
        padding: 0.55rem 1.4rem; font-weight: 600; }}
div.stButton > button:hover {{ background: #F97316; color: white; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; font-size: 1.05rem; }}
.emoji {{ height: 120px; border-radius: 10px; display: flex; align-items: center;
        justify-content: center; font-size: 3.2rem; background: linear-gradient(135deg, #CCFBF1, #FED7AA); }}
.card-title {{ margin: 10px 0 4px; font-size: 1.02rem; font-weight: 700; color: #134E4A; }}
.tag {{ display: inline-block; background: #CCFBF1; color: #0F766E; border-radius: 20px;
        padding: 2px 10px; font-size: .75rem; margin: 2px 6px 0 0; }}
.score {{ margin-top: 8px; font-weight: 700; color: #F97316; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 14px; background: white;
        box-shadow: 0 3px 10px rgba(0,0,0,.06); }}
</style>
""", unsafe_allow_html=True)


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


def render_cards(recs, score_label, score_col):
    """Show recommendations as photo cards (falls back to an emoji tile when no image exists)."""
    cols = st.columns(len(recs))
    for col, (_, r) in zip(cols, recs.iterrows()):
        with col, st.container(border=True):
            img = find_image(slug(r['Attraction']))
            if img is not None:
                st.image(load_card_image(str(img)), width='stretch')
            else:
                st.markdown(f'<div class="emoji">{TYPE_EMOJI.get(r["AttractionType"], "📍")}</div>',
                            unsafe_allow_html=True)
            st.markdown(f'<div class="card-title">{r["Attraction"]}</div>'
                        f'<span class="tag">{r["AttractionType"]}</span>'
                        f'<span class="tag">{r["AttractionCity"]}</span>'
                        f'<div class="score">⭐ {score_label}: {r[score_col]}</div>',
                        unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header('About this app')
    st.write('Predicts how a traveller is likely to visit (Business, Couples, Family, Friends or Solo), '
             'estimates the rating they would give, and recommends attractions.')
    st.write('Built with Python, scikit-learn and Streamlit.')
    st.markdown('[View code on GitHub](https://github.com/laxmikantpendam/tourism-experience-analytics)')
    st.caption('Labmentix project: Tourism Experience Analytics')

# ---------------------------------------------------------------- layout
st.markdown(
    '<div class="hero"><h1>🌴 Tourism Experience Analytics</h1>'
    '<p>Visit-mode prediction, rating prediction and personalised attraction recommendations '
    'for Bali, Malang and Yogyakarta.</p></div>', unsafe_allow_html=True)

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
        render_cards(recommend_for_segment(continent, mode_used), 'Avg rating', 'AvgRating')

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
            render_cards(recs, 'Predicted rating', 'PredictedRating')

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

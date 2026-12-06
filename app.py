"""PhishGuard — Streamlit frontend. Run from the project root."""
import sys
from pathlib import Path
from urllib.parse import urlsplit
from datetime import datetime
import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
st.set_page_config(page_title='PhishGuard', page_icon='🛡️', layout='wide')

st.markdown('''<style>
.stApp {background: #0b1220; color: #e2e8f0;}
[data-testid="stSidebar"] {background: #111c30;}
[data-testid="stMetric"] {background: #142137; border: 1px solid #263750; border-radius: 14px; padding: 18px;}
.stButton > button {border-radius: 10px; font-weight: 600;}
h1,h2,h3 {letter-spacing: -0.025em;}
.hero {padding: 24px 0 12px; color: #94a3b8; font-size: 17px;}
.eyebrow {color: #38bdf8; font-size: 12px; font-weight: 700; letter-spacing: 2px;}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_backend():
    from predict import predict_url
    from feature_extraction import feature_extraction
    return predict_url, feature_extraction

if 'history' not in st.session_state:
    st.session_state.history = []
if 'last_scan' not in st.session_state:
    st.session_state.last_scan = None

with st.sidebar:
    st.title('PhishGuard')
    st.caption('URL INTELLIGENCE / PROTOTYPE')
    page = st.radio('Navigation', ['URL scanner', 'Scan history', 'About'], label_visibility='collapsed')
    st.divider()
    st.caption('ENGINE')
    st.write('Random Forest · 8 URL features')
    st.warning('Known limitation: URLs without www may be incorrectly flagged. Do not use as a security verdict.')
    st.caption('URLs are analyzed locally by the model. This interface does not open the submitted website.')


def validate_url(value):
    value = value.strip()
    if not value or any(c.isspace() for c in value):
        raise ValueError('Enter a URL without spaces.')
    try:
        parsed = urlsplit(value)
        if parsed.scheme.lower() not in ('http', 'https') or not parsed.hostname:
            raise ValueError('Enter a complete HTTP or HTTPS URL, including the scheme.')
        _ = parsed.port
    except ValueError as exc:
        raise ValueError('Enter a valid HTTP or HTTPS URL, such as https://example.com.') from exc
    return value


def show_result(scan):
    result, features = scan['result'], scan['features']
    st.subheader('Analysis results')
    st.code(result['url'], language=None)
    if result['prediction'] == 'Phishing':
        st.error('⚠ Potential phishing — flagged by the model')
    else:
        st.success('Likely legitimate — according to the model')
    p = float(result['phishing_probability'])
    q = float(result['legitimate_probability'])
    a, b = st.columns(2)
    a.metric('Estimated phishing probability', f'{p:.2%}')
    a.progress(max(0., min(1., p)))
    b.metric('Estimated legitimate probability', f'{q:.2%}')
    b.progress(max(0., min(1., q)))
    st.caption('Model scores are not calibrated guarantees of real-world safety.')
    st.divider()
    st.subheader('URL feature analysis')
    a, b, c, d = st.columns(4)
    a.metric('Length', features['url_length'])
    b.metric('Digits', features['num_digits'])
    c.metric('Hyphens', features['num_hyphens'])
    d.metric('Dots', features['num_dots'])
    a, b, c, d = st.columns(4)
    a.metric('Subdomains', features['num_subdomains'])
    b.metric('HTTPS', 'Yes' if features['uses_https'] else 'No')
    c.metric('Keyword matches', features['num_suspicious_keywords'])
    d.metric('IP hostname', 'Yes' if features['is_ip_address'] else 'No')
    st.write('**Hostname:**', str(features.get('domain_name', 'Unknown')))
    keywords = ['login','verify','secure','account','update','password','confirm','bank','urgent','reward','free']
    matches = [word for word in keywords if word in result['url'].lower()]
    st.write('**Keyword matches:**', ', '.join(matches) if matches else 'None')
    with st.expander('How to interpret these features'):
        st.write('Long URLs, digits, subdomains and certain words may occur in both legitimate and phishing URLs. HTTPS encrypts a connection but does not prove trustworthiness. These are descriptive features, not explanations of the individual model decision.')

if page == 'URL scanner':
    st.title('Analyze a URL')
    st.markdown('<div class="hero">Inspect URL characteristics and explore predictions from the PhishGuard classifier.</div>', unsafe_allow_html=True)
    with st.form('scan_form'):
        url = st.text_input('Website URL', placeholder='https://www.example.com', max_chars=4096)
        submitted = st.form_submit_button('Analyze URL', type='primary', use_container_width=True)
    if submitted:
        st.session_state.last_scan = None
        try:
            url = validate_url(url)
            with st.spinner('Analyzing URL features…'):
                predict_url, extract = load_backend()
                result = predict_url(url)
                features = extract(url)
            scan = {'result': result, 'features': features, 'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            st.session_state.last_scan = scan
            st.session_state.history.insert(0, scan)
            st.session_state.history = st.session_state.history[:100]
        except ValueError as exc:
            st.error(str(exc))
        except Exception:
            st.error('Analysis failed. Check that the saved model and backend dependencies are available, and inspect the terminal for details.')
            import traceback
            traceback.print_exc()
    if st.session_state.last_scan:
        show_result(st.session_state.last_scan)
    else:
        st.info('Enter a complete URL above to begin. No website visit is required.')
elif page == 'Scan history':
    st.title('Scan history')
    st.caption('Up to 100 scans, stored only in this browser session. URLs may contain sensitive information.')
    if st.button('Clear history'):
        st.session_state.history = []
        st.session_state.last_scan = None
    if st.session_state.history:
        rows = [{'Time': s['time'], 'URL': s['result']['url'], 'Prediction': s['result']['prediction'], 'Phishing score': f"{s['result']['phishing_probability']:.2%}"} for s in st.session_state.history]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info('No scans yet.')
else:
    st.title('About PhishGuard')
    st.write('PhishGuard is an experimental machine learning project that classifies URLs using eight lexical and structural features.')
    st.subheader('How it works')
    st.write('URL input → Feature extraction → Random Forest → Classification and estimated probabilities.')
    st.subheader('Limitations')
    st.write('The current training dataset exhibits a known www-related bias. The model can confidently misclassify legitimate URLs, and malicious URLs can evade detection. It does not inspect page content, verify ownership, or check live threat intelligence. Never rely on its output alone.')
    st.subheader('Privacy')
    st.write('Scan history is held in Streamlit session state, not a database. Avoid submitting URLs containing passwords, tokens or other private information. Your existing backend may print debugging information to the terminal.')

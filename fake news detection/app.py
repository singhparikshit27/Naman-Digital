import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
from newspaper import Article 


def set_background_and_style():
    
    image_url = "https://images.unsplash.com/photo-1572949645841-094f3a9c4c94?auto=format&fit=crop&q=80&w=1974"
    
    st.markdown(f"""
    <style>
    /* Main App Background */
    .stApp {{
        background: linear-gradient(rgba(0,0,0,0.6), rgba(0,0,0,0.3), rgba(0,0,0,0.6)), url("{image_url}");
        background-size: cover; background-position: center; background-repeat: no-repeat; background-attachment: fixed;
    }}

    /* Hiding Streamlit's default elements */
    [data-testid="stHeader"], footer, [data-testid="stMainMenu"] {{
        visibility: hidden;
    }}

    /* Main Content Block */
    div.block-container {{
        margin-top: 7vh !important;
        max-width: 800px; background-color: rgba(255, 255, 255, 0.9); color: #333333;
        border-radius: 20px; padding: 2rem 3rem; box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        backdrop-filter: blur(7.0px); -webkit-backdrop-filter: blur(7.0px); border: 1px solid rgba(255, 255, 255, 0.18);
    }}

    /* Button Style */
    .stButton > button {{
        background-color: #007BFF; color: white !important; font-weight: bold; border: none;
        border-radius: 5px; padding: 0.5rem 1rem;
    }}
    .stButton > button:hover {{
        background-color: #0056b3;
    }}

    /* Custom Tab Styling */
    [data-testid="stTabs"] {{
        background-color: rgba(230, 230, 230, 0.5); border-radius: 8px;
    }}
    [data-testid="stTab"][aria-selected="true"] p {{
        font-weight: bold; color: #0056b3;
    }}
    [data-testid="stTab"]:not([aria-selected="true"]) p {{
        color: #444444;
    }}
    
    /* --- FINAL, MOST POWERFUL FIX for Result Styling --- */
    /* This targets the container AND everything inside it (*) to force the color */

    /* Style for the 'Real News' success message */
    [data-testid="stNotificationContentSuccess"], [data-testid="stNotificationContentSuccess"] * {{
        color: #0d5c13 !important; /* Force a strong, dark green */
        font-weight: bold !important;
    }}

    /* Style for the 'Fake News' error message */
    [data-testid="stNotificationContentError"], [data-testid="stNotificationContentError"] * {{
        color: #a40000 !important; /* Force a strong, dark red */
        font-weight: bold !important;
    }}
    
    /* Style for the 'Warning' message */
    [data-testid="stNotificationContentWarning"], [data-testid="stNotificationContentWarning"] * {{
        color: #996500 !important; /* Force a strong, dark orange/amber */
        font-weight: bold !important;
    }}

    </style>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model = joblib.load('models/model.pkl')
    vectorizer = joblib.load('models/vectorizer.pkl')
    return model, vectorizer

def preprocess_text(text):
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub('[^a-z]', ' ', text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

#Streamlit App (interactive ui)

st.set_page_config(page_title="TruthFinder", page_icon="📰")
set_background_and_style()

st.title("📰 TruthFinder: Fake News Detector")

# model load and vectorizer
model, vectorizer = load_model()

# Tabbed Interface
tab1, tab2 = st.tabs(["Analyze by Text", "Analyze by URL"])

# Tab 1- Analyze by Text
with tab1:
    st.subheader("Paste the news article text below")
    text_input = st.text_area("Article Text", "", height=250, label_visibility="collapsed")
    if st.button("Analyze Text"):
        if text_input:
            with st.spinner('Analyzing...'):
                cleaned_input = preprocess_text(text_input)
                input_vec = vectorizer.transform([cleaned_input])
                prediction = model.predict(input_vec)
                st.subheader("Analysis Result")
                if prediction[0] == 1:
                    st.error("This article is likely FAKE NEWS.", icon="❌")
                else:
                    st.success("This article is likely REAL NEWS.", icon="✅")
        else:
            st.warning("Please enter some text to analyze.", icon="⚠️")

# Tab 2 - Analyze by URL
with tab2:
    st.subheader("Paste the news article URL below")
    url_input = st.text_input("Article URL", label_visibility="collapsed")
    if st.button("Analyze URL"):
        if url_input:
            with st.spinner('Fetching and analyzing the article... This may take a moment.'):
                try:
                    article = Article(url_input)
                    article.download()
                    article.parse()
                    
                    article_text = article.text
                    
                    if not article_text:
                         st.error("Could not extract article text. The site may be blocking scrapers or the format is incompatible.")
                    else:
                        cleaned_input = preprocess_text(article_text)
                        input_vec = vectorizer.transform([cleaned_input])
                        prediction = model.predict(input_vec)

                        st.subheader("Analysis Result")
                        if prediction[0] == 1:
                            st.error("This article is likely FAKE NEWS.", icon="❌")
                        else:
                            st.success("This article is likely REAL NEWS.", icon="✅")
                        
                        with st.expander("Show Extracted Text"):
                            st.write(article_text)
                
                except Exception as e:
                    st.error(f"An error occurred. Please check the URL and try again. Error: {e}")
        else:
            st.warning("Please enter a URL to analyze.", icon="⚠️")
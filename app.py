
import streamlit as st
import pandas as pd
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import textstat
import os

# Download necessary NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Load trusted URLs
@st.cache_resource
def load_trusted_urls(file_path):
    try:
        trusted_urls_df = pd.read_csv(file_path)
        st.success("Trusted URLs dataset loaded successfully!")
        return trusted_urls_df
    except FileNotFoundError:
        st.error(f"Error: The file '{file_path}' was not found.")
        st.info("Please upload 'news.csv' or provide the correct path.")
        return pd.DataFrame(columns=['url'])
    except Exception as e:
        st.error(f"An error occurred while loading the dataset: {e}")
        return pd.DataFrame(columns=['url'])

# is_trusted_source function
def is_trusted_source(url, trusted_urls_df):
  try:
    parsed_url = urlparse(url)
    base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
    return base_url in trusted_urls_df['url'].values
  except Exception as e:
    st.error(f"Error parsing URL: {e}")
    return False

# extract_article_text function
def extract_article_text(url):
    try:
        response = requests.get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        article_tags = ['article', 'div', 'p']
        main_content = None
        for tag in article_tags:
            main_content = soup.find(tag)
            if main_content:
                break
        if main_content:
            text_content = main_content.get_text(separator='\n', strip=True)
            return text_content
        else:
            st.warning(f"Could not find main content for URL: {url}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"Error fetching URL {url}: {e}")
        return None
    except Exception as e:
        st.error(f"An error occurred while processing URL {url}: {e}")
        return None

# clean_and_preprocess_text function
def clean_and_preprocess_text(raw_text):
    if raw_text is None:
        return None
    clean_text = re.sub(r'<.*?>', '', raw_text)
    clean_text = re.sub(r'[^a-zA-Z\s]', '', clean_text)
    clean_text = clean_text.lower()
    tokens = word_tokenize(clean_text)
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    processed_text = ' '.join(filtered_tokens)
    return processed_text

# analyze_article_content function
def analyze_article_content(preprocessed_text):
    if preprocessed_text is None:
        return None
    analyzer = SentimentIntensityAnalyzer()
    sentiment_score = analyzer.polarity_scores(preprocessed_text)
    flesch_kincaid = textstat.flesch_kincaid_grade(preprocessed_text)
    ari_score = textstat.automated_readability_index(preprocessed_text)
    analysis_results = {
        "sentiment": sentiment_score,
        "flesch_kincaid_grade": flesch_kincaid,
        "automated_readability_index": ari_score,
        "fact_verification_status": "Not performed (requires advanced techniques/APIs)"
    }
    return analysis_results

# assess_article_trustworthiness function
def assess_article_trustworthiness(url, trusted_urls_df):
    if is_trusted_source(url, trusted_urls_df):
        return {
            "assessment": "Likely Real",
            "reasoning": "The article is from a trusted news source."
        }
    st.info(f"Source not trusted. Attempting content analysis for: {url}")
    article_text = extract_article_text(url)
    if not article_text:
        return {
            "assessment": "Assessment Incomplete",
            "reasoning": "Could not extract article content for analysis."
        }
    preprocessed_text = clean_and_preprocess_text(article_text)
    if not preprocessed_text:
         return {
            "assessment": "Assessment Incomplete",
            "reasoning": "Could not preprocess article content for analysis."
        }
    content_analysis_results = analyze_article_content(preprocessed_text)
    if not content_analysis_results:
         return {
            "assessment": "Assessment Incomplete",
            "reasoning": "Could not perform content analysis."
        }
    sentiment_compound = content_analysis_results['sentiment']['compound']
    flesch_kincaid = content_analysis_results['flesch_kincaid_grade']
    ari_score = content_analysis_results['automated_readability_index']
    sentiment_threshold_fake = -0.5
    readability_threshold_fake_fk = 8
    readability_threshold_fake_ari = 10
    if sentiment_compound < sentiment_threshold_fake or \
       flesch_kincaid > readability_threshold_fake_fk or \
       ari_score > readability_threshold_fake_ari:
         return {
            "assessment": "Potentially Fake",
            "reasoning": (
                f"Source not trusted. Content analysis indicates potential issues:"
                f" Sentiment (compound): {sentiment_compound:.2f},"
                f" Flesch-Kincaid Grade: {flesch_kincaid:.2f},"
                f" ARI Score: {ari_score:.2f}."
            )
        }
    else:
        return {
            "assessment": "Likely Real (Content Analysis)",
            "reasoning": (
                "Source not trusted, but content analysis did not strongly indicate fake news."
                f" Sentiment (compound): {sentiment_compound:.2f},"
                f" Flesch-Kincaid Grade: {flesch_kincaid:.2f},"
                f" ARI Score: {ari_score:.2f}."
            )
        }

# --- Streamlit App Layout ---

st.title("Fake News Detector")

st.write("Enter a news article URL to check its trustworthiness.")

# Use a text input for the URL
user_url = st.text_input("News Article URL:")

# Load the trusted URLs dataset
trusted_urls_file_path = '/content/news.csv' # Update this path if your file is elsewhere
trusted_urls_df = load_trusted_urls(trusted_urls_file_path)

# Add a button to trigger the assessment
if st.button("Assess Article"):
    if user_url:
        if not trusted_urls_df.empty:
            assessment_results = assess_article_trustworthiness(user_url, trusted_urls_df)

            st.subheader("Assessment Results:")
            st.write(f"**URL:** {user_url}")
            st.write(f"**Classification:** {assessment_results.get('assessment', 'Assessment Failed')}")
            st.write(f"**Reasoning:** {assessment_results.get('reasoning', 'No reasoning provided.')}")
        else:
            st.warning("Trusted URLs dataset not loaded. Cannot perform assessment.")
    else:
        st.warning("Please enter a URL to assess.")

import pandas as pd
import numpy as np
import os
import re
import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer

# Download required NLTK resources programmatically
print("Downloading NLTK resources...")
nltk.download('vader_lexicon', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

def clean_text(text):
    """
    Cleans raw text by lowercasing, removing punctuation, 
    tokenizing, and removing English stopwords.
    """
    if not isinstance(text, str) or text.strip() == "":
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove punctuation
    # Replaces punctuation characters with empty string or space
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    
    # 3. Tokenize
    tokens = word_tokenize(text)
    
    # 4. Remove stopwords
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    
    # 5. Rejoin tokens into a clean string
    return " ".join(filtered_tokens)

def process_text_and_extract_features(df, text_column='open_comment'):
    """
    Cleans text, calculates VADER sentiment, and generates TF-IDF features.
    Returns the dataframe with appended sentiment and tfidf columns.
    """
    df = df.copy()
    print("Pre-processing survey text comments...")
    # Clean the comments and save to a temporary column
    df['cleaned_comment'] = df[text_column].apply(clean_text)
    
    # 1. Calculate Sentiment Intensity using VADER
    print("Calculating sentiment scores with VADER...")
    sia = SentimentIntensityAnalyzer()
    
    # VADER works best on the raw text (retaining capitalizations/punctuation for nuance), 
    # but we can apply it to the comment. Let's calculate compound score.
    # Note: VADER is case-sensitive, so we pass the raw text_column if available, 
    # but since comments are short and sometimes empty, we handle cases where it's NaN/empty.
    sentiment_scores = []
    for comment in df[text_column]:
        if not isinstance(comment, str) or comment.strip() == "":
            sentiment_scores.append(0.0)
        else:
            scores = sia.polarity_scores(comment)
            sentiment_scores.append(scores['compound'])
            
    df['sentiment_score'] = sentiment_scores
    
    # 2. TF-IDF Feature Extraction
    print("Fitting TfidfVectorizer and extracting features...")
    # Set max_features to 50 to avoid high dimensionality
    # Use binary=True since these comments are short, and sublinear_tf=True
    tfidf = TfidfVectorizer(max_features=50, stop_words='english')
    
    # If all comments are empty, handling fit_transform is important
    if df['cleaned_comment'].str.strip().eq("").all():
        # Handle edge case where no comments contain words
        print("Warning: All comments are empty. Creating dummy TF-IDF features.")
        tfidf_features = pd.DataFrame(0.0, index=df.index, columns=[f"tfidf_word_{i}" for i in range(50)])
    else:
        tfidf_matrix = tfidf.fit_transform(df['cleaned_comment'])
        feature_names = tfidf.get_feature_names_out()
        tfidf_cols = [f"tfidf_{name}" for name in feature_names]
        tfidf_features = pd.DataFrame(tfidf_matrix.toarray(), index=df.index, columns=tfidf_cols)
        
    # 3. Concatenate TF-IDF matrix back to dataframe
    df = pd.concat([df, tfidf_features], axis=1)
    print("NLP processing completed.")
    return df

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(base_dir, "data", "processed", "clean_survey_data.csv")
    
    if os.path.exists(file_path):
        data = pd.read_csv(file_path)
        processed_data = process_text_and_extract_features(data, 'open_comment')
        processed_data.to_csv(file_path, index=False)
        print(f"Text processing features appended and saved to {file_path}")
    else:
        print(f"Error: {file_path} does not exist. Please run data_cleaning.py first.")

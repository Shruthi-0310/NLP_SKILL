# ============================================
# IMDb 50K Movie Review Cleaning System
# ============================================

import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# Download NLTK resources
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

# 1. Load the given IMDb dataset
df = pd.read_csv("IMDB Dataset.csv")

print("Original Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# 2. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 3. Check duplicate reviews
print("\nDuplicate Reviews:", df['review'].duplicated().sum())

# Remove duplicate reviews
df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)

# Stopwords and stemmer
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

# 4-7. Text cleaning function
def clean_text(text):
    text = text.lower()                          # Convert to lowercase
    text = re.sub(r'<.*?>', '', text)            # Remove HTML tags
    text = re.sub(r'http\S+|www\S+', '', text)   # Remove URLs
    text = re.sub(r'[^a-z\s]', '', text)         # Remove punctuation/numbers
    words = word_tokenize(text)                  # Tokenization
    words = [w for w in words if w not in stop_words]  # Stopword removal
    words = [stemmer.stem(w) for w in words]     # Stemming
    return ' '.join(words)

# 8. Create cleaned_review column
df['cleaned_review'] = df['review'].apply(clean_text)

# 9. Compare original and cleaned reviews
print("\nOriginal Review:")
print(df['review'].iloc[0])

print("\nCleaned Review:")
print(df['cleaned_review'].iloc[0])

print("\nComparison:")
print(df[['review', 'cleaned_review']].head(3))

# 10. Export preprocessed dataset
df.to_csv("IMDB_Preprocessed.csv", index=False)

print("\n===================================")
print("Preprocessing completed successfully!")
print("File saved as: IMDB_Preprocessed.csv")
print("Final Dataset Shape:", df.shape)
print("===================================")

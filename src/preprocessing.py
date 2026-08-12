# AI-Driven Phishing Email Detection Using NLP
# Data Cleaning & NLP Preprocessing

import pandas as pd
import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download NLTK stopwords
nltk.download("stopwords")

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


# Clean and preprocess email text
def clean_email(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Remove HTML, URLs and email addresses
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)

    # Remove numbers and punctuation
    text = re.sub(r"\d+", "", text)
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove extra spaces
    text = " ".join(text.split())

    # Remove stopwords and apply stemming
    words = [
        stemmer.stem(word)
        for word in text.split()
        if word not in stop_words
    ]

    return " ".join(words)


# Load dataset
print("=" * 50)
print("LOADING DATASET")
print("=" * 50)

df = pd.read_csv(
    "dataset/raw/phishing_email.csv"
)

print("Original Shape:", df.shape)


# Remove duplicate rows
duplicates = df.duplicated().sum()
print("Duplicate Rows:", duplicates)

df = df.drop_duplicates()

print("After Removing Duplicates:", df.shape)


# Clean email text
print("\nCleaning Email Text...")

df["text_combined"] = df["text_combined"].apply(
    clean_email
)


# Remove empty emails
df = df[
    df["text_combined"].str.strip() != ""
]


# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())


# Save cleaned dataset
df.to_csv(
    "dataset/cleaned/cleaned_emails.csv",
    index=False
)


# Final report
print("\n" + "=" * 50)
print("PHASE 3 COMPLETED")
print("=" * 50)

print("Final Shape:", df.shape)
print("Duplicates:", df.duplicated().sum())

print("\nCleaned Dataset:")
print("dataset/cleaned/cleaned_emails.csv")

print("\nSample Emails:")
print(df.sample(5))
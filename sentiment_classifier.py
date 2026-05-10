# PRODUCT REVIEW SENTIMENT CLASSIFIER

# IMPORT REQUIRED LIBRARIES

import pandas as pd
import nltk
import matplotlib.pyplot as plt

from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.metrics import accuracy_score, f1_score

 
# DOWNLOAD VADER LEXICON

nltk.download('vader_lexicon')


# LOAD AMAZON REVIEW DATASET


reviews_df = pd.read_csv(
    r"C:\Users\Burhan Amdad\Desktop\Task-1\amazon_reviews.csv"
)


# DISPLAY DATASET INFORMATION


print("\n===================================")
print("AMAZON REVIEW DATASET INFORMATION")
print("===================================")

print("\nDataset Columns:")
print(reviews_df.columns)

print("\nFirst 5 Rows:")
print(reviews_df.head())

# CLEAN DATASET

# Select important columns
reviews_df = reviews_df[['content', 'score']]

# Remove missing values
reviews_df = reviews_df.dropna()

# Rename columns
reviews_df.columns = ['review', 'rating']

# LIMIT DATASET SIZE

# Process first 5000 reviews
reviews_df = reviews_df.head(5000)

# CONVERT RATINGS TO SENTIMENT LABELS

def rating_to_sentiment(rating):

    if rating >= 4:
        return "positive"

    elif rating == 3:
        return "neutral"

    else:
        return "negative"

# Create actual sentiment labels
reviews_df['actual_sentiment'] = reviews_df[
    'rating'
].apply(
    rating_to_sentiment
)

# INITIALIZE VADER MODEL

vader_model = SentimentIntensityAnalyzer()

# SENTIMENT ANALYSIS FUNCTION

def analyze_review_sentiment(review_text):

    # Get sentiment scores
    sentiment_scores = vader_model.polarity_scores(
        str(review_text)
    )

    compound_score = sentiment_scores['compound']

    # Predict sentiment category
    if compound_score >= 0.05:
        predicted_label = "positive"

    elif compound_score <= -0.05:
        predicted_label = "negative"

    else:
        predicted_label = "neutral"

    # Calculate confidence score
    confidence_value = max(
        sentiment_scores['pos'],
        sentiment_scores['neu'],
        sentiment_scores['neg']
    )

    return predicted_label, confidence_value

# BATCH PROCESSING

sentiment_results = reviews_df['review'].apply(
    analyze_review_sentiment
)

# STORE MODEL PREDICTIONS

reviews_df['predicted_sentiment'] = sentiment_results.apply(
    lambda result: result[0]
)

reviews_df['confidence_score'] = sentiment_results.apply(
    lambda result: round(result[1], 2)
)

# MODEL EVALUATION

accuracy_result = accuracy_score(
    reviews_df['actual_sentiment'],
    reviews_df['predicted_sentiment']
)

f1_result = f1_score(
    reviews_df['actual_sentiment'],
    reviews_df['predicted_sentiment'],
    average='weighted'
)

# DISPLAY PERFORMANCE RESULTS

print("\n===================================")
print("SENTIMENT ANALYSIS PERFORMANCE")
print("===================================")

print(f"\nAccuracy Score : {accuracy_result:.2f}")

print(f"F1 Score       : {f1_result:.2f}")

# CREATE OUTPUT DATAFRAME

final_output_df = reviews_df[[
    'review',
    'actual_sentiment',
    'predicted_sentiment',
    'confidence_score'
]]


# EXPORT OUTPUT CSV

final_output_df.to_csv(
    r"C:\Users\Burhan Amdad\Desktop\Task-1\output_predictions.csv",
    index=False
)

# CREATE SENTIMENT CHART

sentiment_counts = reviews_df[
    'predicted_sentiment'
].value_counts()

plt.figure(figsize=(7, 5))

plt.bar(
    sentiment_counts.index,
    sentiment_counts.values
)

plt.xlabel("Sentiment")

plt.ylabel("Number of Reviews")

plt.title("Sentiment Distribution")

# Save chart
plt.savefig(
    r"C:\Users\Burhan Amdad\Desktop\Task-1\sentiment_chart.png"
)

# Show chart
plt.show()

# SUCCESS MESSAGE

print("\nOutput CSV created successfully!")

print("\nChart created successfully!")

print("\nFiles Saved At:")

print(
    r"C:\Users\Burhan Amdad\Desktop\Task-1\output_predictions.csv"
)

print(
    r"C:\Users\Burhan Amdad\Desktop\Task-1\sentiment_chart.png"
)
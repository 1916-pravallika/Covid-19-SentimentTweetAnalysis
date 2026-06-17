import sys
import os

# Ensure terminal output handles UTF-8 (emojis etc)
if sys.stdout.encoding != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from sentiment_engine import (
    get_clean_text,
    sentence_sentiment,
    word_sentiment,
    aspect_sentiment,
)

def test_models():
    test_cases = [
    "The vaccination campaign is progressing well, but some rural areas still lack access.",
    "The economy is recovering from the pandemic, but some sectors continue to struggle.",
    "Vaccines have reduced severe illness, but breakthrough infections still occur.",
    "The healthcare system has improved its response, but staffing shortages remain.",
    "Public awareness has increased, although misinformation continues to spread online.",
    "COVID-19 cases were reported in multiple districts this week.",
    "The health department released its monthly COVID statistics.",
    "Vaccination centers will remain open from Monday to Saturday.",
    "Many families are struggling after losing loved ones to COVID-19.",
    "The shortage of medical supplies has worsened the crisis.",
    "Citizens are worried about the rise in severe infections.",
    "The new variant is spreading faster than expected.",
    "The government successfully expanded vaccination centers across the country.",
    "Healthcare workers have done an outstanding job during the pandemic.",
    "Schools are reopening safely as COVID cases continue to decline.",
    "New studies show encouraging results for the updated COVID vaccine.",
    "The devastating surge in infections has created widespread fear and anxiety.",
    "The successful vaccination drive is a remarkable achievement.",
    "The outbreak has become a serious threat to public health."
    ]

    print("=== Sentiment Model Verification ===\n")

    for i, text in enumerate(test_cases, 1):
        print(f"Test Case {i}: {text}")
        
        # 1. Cleaning
        clean = get_clean_text(text)
        print(f"  [Clean Text]: {clean}")

        # 2. Sentence-Level (VADER)
        sent = sentence_sentiment(clean)
        print(f"  [Sentence-Level]: {sent['label']} (Compound: {sent['compound']:.4f})")

        # 3. Word-Level
        words = word_sentiment(clean)
        print(f"  [Word-Level Hits]: {[(w['word'], w['compound']) for w in words if w['label'] != 'neutral']}")

        # 4. Aspect-Based
        aspects = aspect_sentiment(clean)
        print(f"  [Aspects]: {[(a['aspect'], a['label'], a['compound']) for a in aspects]}")
        print("-" * 40)

if __name__ == "__main__":
    try:
        test_models()
        print("\nVerification completed successfully.")
    except Exception as e:
        print(f"\nVerification failed with error: {e}")
        sys.exit(1)

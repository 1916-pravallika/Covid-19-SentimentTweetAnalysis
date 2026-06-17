
import re
import emoji
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------------------------------------------------------------
# INITIALIZATION
# ---------------------------------------------------------------------

_analyzer = SentimentIntensityAnalyzer()
_lemmatizer = WordNetLemmatizer()


def _download_nltk():
    try:
        nltk.data.find("corpora/stopwords")
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)


_download_nltk()

_STOPWORDS = set(stopwords.words("english"))

# ---------------------------------------------------------------------
# COVID SENTIMENT RULES
# ---------------------------------------------------------------------

POSITIVE_PHRASES = [
    "lowest hospitalization",
    "lowest hospitalization rate",
    "reduced cases",
    "declining cases",
    "recovery rates improving",
    "vaccination success",
    "vaccination drive progressing",
    "fewer admissions",
    "fully vaccinated",
    "cases decreased",
    "recoveries increased",
    "pandemic under control",
    # Healthcare improvements
    "extended operating hours",
    "testing centers extended",
    "expanded testing",
    "increased testing capacity",
    "more testing centers",
    "vaccination centers expanded",
    "additional healthcare services",
    "healthcare services improved",
    "medical facilities expanded",
]

NEGATIVE_PHRASES = [
    "rising cases",
    "increase in cases",
    "new outbreak",
    "hospital overcrowding",
    "death toll",
    "rapid spread",
    "new variant",
    "surge in infections",
    "hospital struggling",
    "cases increasing",
    "infection rate rising",
    "critical condition",
    "shortage of beds",
    "lockdown imposed",
]

COVID_ASPECTS = {
    "covid",
    "covid19",
    "covid-19",
    "vaccine",
    "vaccination",
    "hospital",
    "hospitals",
    "variant",
    "mask",
    "infection",
    "cases",
    "case",
    "recovery",
    "recoveries",
    "pandemic",
    "virus",
    "lockdown",
    "testing",
    "healthcare",
    "medical",
    "facility",
    "facilities",
}

# ---------------------------------------------------------------------
# PIPELINE STEP 1
# ---------------------------------------------------------------------

def step_tokenization(text: str):
    tokens = text.split()
    return " ".join(tokens), "Splitting sentences into words/tokens"


# ---------------------------------------------------------------------
# PIPELINE STEP 2
# ---------------------------------------------------------------------

def step_lowercasing(text: str):
    return text.lower(), "Converting text to lowercase"


# ---------------------------------------------------------------------
# PIPELINE STEP 3
# ---------------------------------------------------------------------

def step_noise_removal(text: str):

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(r"http\S+|www\.\S+", " ", text)

    text = text.replace("COVID-19", "covid19")
    text = text.replace("covid-19", "covid19")

    text = emoji.demojize(text)

    text = re.sub(r"[^a-zA-Z0-9_\\s]", " ", text)

    text = re.sub(r"\b\d+\b", " ", text)

    return (
        " ".join(text.split()),
        "Removing HTML, URLs, numbers and special characters",
    )


# ---------------------------------------------------------------------
# PIPELINE STEP 4
# ---------------------------------------------------------------------

def step_stop_word_removal(text: str):

    negations = {"not", "no", "never", "n't"}

    tokens = text.split()

    filtered = [
        word
        for word in tokens
        if word not in _STOPWORDS or word in negations
    ]

    return (
        " ".join(filtered),
        "Removing stop words while preserving negations",
    )


# ---------------------------------------------------------------------
# PIPELINE STEP 5
# ---------------------------------------------------------------------

def step_lemmatization(text: str):

    tokens = text.split()

    lemmas = [_lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(lemmas), "Reducing words to root form"


# ---------------------------------------------------------------------
# PIPELINE STEP 6
# ---------------------------------------------------------------------

def step_handling_negations(text: str):

    tokens = text.split()

    result = []

    i = 0

    while i < len(tokens):

        if tokens[i] in ["not", "no", "never", "n't"]:

            if i + 1 < len(tokens):
                result.append(f"not_{tokens[i+1]}")
                i += 2
                continue

        result.append(tokens[i])
        i += 1

    return " ".join(result), "Handling negations"


# ---------------------------------------------------------------------
# PIPELINE STEP 7
# ---------------------------------------------------------------------

def step_normalization(text: str):

    slang_map = {
        "omg": "oh my god",
        "lol": "laugh out loud",
        "brb": "be right back",
        "btw": "by the way",
        "u": "you",
        "r": "are",
        "covid19": "covid-19",
    }

    tokens = text.split()

    normalized = [slang_map.get(word, word) for word in tokens]

    return " ".join(normalized), "Normalizing slang words"


PIPELINE = [
    step_tokenization,
    step_lowercasing,
    step_noise_removal,
    step_stop_word_removal,
    step_lemmatization,
    step_handling_negations,
    step_normalization,
]


# ---------------------------------------------------------------------
# PIPELINE RUNNER
# ---------------------------------------------------------------------

def run_pipeline(text: str):

    steps = []

    current = text

    for idx, fn in enumerate(PIPELINE):

        result, desc = fn(current)

        steps.append(
            {
                "step_no": idx + 1,
                "step_name": fn.__name__.replace("step_", "").replace("_", " ").title(),
                "description": desc,
                "result_text": result,
            }
        )

        current = result

    return steps


def get_clean_text(text: str):

    return run_pipeline(text)[-1]["result_text"]


# ---------------------------------------------------------------------
# SENTENCE SENTIMENT
# ---------------------------------------------------------------------

def sentence_sentiment(text: str):

    scores = _analyzer.polarity_scores(text)

    compound = scores["compound"]

    lower_text = text.lower()

    for phrase in POSITIVE_PHRASES:
        if phrase in lower_text:
            compound += 0.40

    for phrase in NEGATIVE_PHRASES:
        if phrase in lower_text:
            compound -= 0.40

    words = set(lower_text.split())
    # Testing & healthcare improvements

    if "testing" in words and "centers" in words:
        compound += 0.30

    if "operating" in words and "hours" in words:
        compound += 0.20

    if "testing" in words and "extended" in words:
        compound += 0.40

    if "hospitalization" in words and "lowest" in words:
        compound += 0.50

    if "reduced" in words and "cases" in words:
        compound += 0.40

    if "declining" in words and "cases" in words:
        compound += 0.40

    if "healthcare" in words and "improved" in words:
        compound += 0.40

    if "medical" in words and "expanded" in words:
        compound += 0.40

    if "operating" in words and "hours" in words and "extended" in words:
        compound += 0.40

    if "lowest" in words and "hospitalization" in words:
        compound += 0.50

    if "recovery" in words or "recoveries" in words:
        compound += 0.20

    if "vaccination" in words or "vaccinated" in words:
        compound += 0.20

    if "variant" in words:
        compound -= 0.25

    if "outbreak" in words:
        compound -= 0.30

    if "panic" in words:
        compound -= 0.30

    if "death" in words:
        compound -= 0.40

    compound = max(-1.0, min(1.0, compound))

    if compound >= 0.05:
        label = "Positive 😊"
    elif compound <= -0.05:
        label = "Negative 😔"
    else:
        label = "Neutral 😐"

    scores["compound"] = compound
    scores["label"] = label

    return scores


# ---------------------------------------------------------------------
# WORD SENTIMENT
# ---------------------------------------------------------------------

def word_sentiment(text: str):

    results = []

    for token in text.split():

        compound = _analyzer.polarity_scores(token)["compound"]

        if compound >= 0.05:
            label = "positive"
        elif compound <= -0.05:
            label = "negative"
        else:
            label = "neutral"

        results.append(
            {
                "word": token,
                "compound": compound,
                "label": label,
            }
        )

    return results


# ---------------------------------------------------------------------
# ASPECT SENTIMENT
# ---------------------------------------------------------------------

def aspect_sentiment(text: str):

    tokens = text.split()

    aspects = []

    for i, token in enumerate(tokens):

        if token not in COVID_ASPECTS:
            continue

        context = " ".join(tokens[max(0, i - 3): i + 4])

        compound = _analyzer.polarity_scores(context)["compound"]

        if compound >= 0.05:
            label = "positive"
        elif compound <= -0.05:
            label = "negative"
        else:
            label = "neutral"

        aspects.append(
            {
                "aspect": token,
                "context": context,
                "compound": compound,
                "label": label,
            }
        )

    return aspects


import re
import fitz  # pymupdf
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------- 1. PDF se text nikalna ----------
def pdf_to_text(file) -> str:
    doc = fitz.open(stream=file.read(), filetype="pdf")
    return "\n".join(page.get_text() for page in doc)

# ---------- 2. Text ko questions me todna ----------
Q_SPLIT = re.compile(r"(?:^|\n)\s*(?:Q\.?\s*)?\d{1,3}\s*[.)]\s+", re.IGNORECASE)

def split_questions(text: str):
    parts = Q_SPLIT.split(text)
    return [re.sub(r"\s+", " ", p).strip() for p in parts if len(p.strip()) > 25]

# ---------- 3. Topic pehchanna ----------
TOPICS = {
    "Synonyms": ["synonym", "similar in meaning", "closest in meaning"],
    "Antonyms": ["antonym", "opposite"],
    "Idioms & Phrases": ["idiom", "phrase", "meaning of the"],
    "One Word Substitution": ["one word", "one-word", "substitute"],
    "Error Spotting": ["error", "incorrect", "spot", "no error"],
    "Fill in the Blanks": ["fill in", "blank", "____"],
    "Active/Passive": ["active voice", "passive voice", "passive"],
    "Direct/Indirect": ["direct speech", "indirect speech", "narration"],
    "Sentence Improvement": ["improve", "replace the", "underlined"],
    "Spelling": ["spelling", "misspelt", "correctly spelt"],
    "Para Jumbles": ["rearrange", "jumble", "sequence"],
    "Cloze Test": ["cloze", "passage"],
    "Comprehension": ["comprehension", "according to the passage"],
}

def detect_topic(q: str) -> str:
    low = q.lower()
    for topic, keys in TOPICS.items():
        if any(k in low for k in keys):
            return topic
    return "Other"

# ---------- 4. Repeat hone wale questions dhoondna ----------
def normalize(q: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", q.lower())

def score_questions(df, threshold=0.85, chunk=1000):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform(df["norm"])
    counts = []
    for i in range(0, X.shape[0], chunk):
        sims = X[i:i + chunk] @ X.T
        counts.extend((sims > threshold).sum(axis=1).A1.tolist())
    df["repeat_count"] = counts
    return df

# ---------- 5. Streamlit UI ----------
st.set_page_config(page_title="SSC English Predictor", layout="wide")
st.title("SSC English - Expected Questions")

files = st.file_uploader("Previous year PDFs upload karo", type="pdf",
                         accept_multiple_files=True)
top_n = st.slider("Kitne expected questions chahiye?", 20, 500, 100)

if files and st.button("Analyse karo"):
    rows = []
    bar = st.progress(0.0)
    for idx, f in enumerate(files):
        text = pdf_to_text(f)
        year = re.search(r"(20\d{2}|19\d{2})", f.name)
        for q in split_questions(text):
            rows.append({"source": f.name,
                         "year": int(year.group(1)) if year else 0,
                         "question": q,
                         "topic": detect_topic(q)})
        bar.progress((idx + 1) / len(files))

    df = pd.DataFrame(rows)
    if df.empty:
        st.error("Koi question nahi mila. PDF scanned ho sakti hai (OCR chahiye).")
        st.stop()

    df["norm"] = df["question"].map(normalize)
    st.success(f"Total {len(df):,} questions mile")

    with st.spinner("Pattern analyse ho raha hai..."):
        df = score_questions(df)

    max_year = max(df["year"].max(), 1)
    df["score"] = df["repeat_count"] + (df["year"] / max_year)

    st.subheader("Topic-wise weightage")
    topic_stats = df["topic"].value_counts().rename_axis("Topic").reset_index(name="Questions")
    topic_stats["%"] = (topic_stats["Questions"] / len(df) * 100).round(1)
    st.dataframe(topic_stats, use_container_width=True)
    st.bar_chart(topic_stats.set_index("Topic")["Questions"])

    st.subheader(f"Top {top_n} expected questions")
    best = (df.sort_values("score", ascending=False)
              .drop_duplicates("norm")
              .head(top_n)[["question", "topic", "repeat_count", "year", "source"]])
    st.dataframe(best, use_container_width=True)

    st.download_button("CSV download karo",
                       best.to_csv(index=False).encode("utf-8-sig"),
                       "expected_questions.csv", "text/csv")
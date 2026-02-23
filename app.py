from flask import Flask, render_template, request, send_file
import pandas as pd
import nltk, re, os
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from deep_translator import GoogleTranslator
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# Download Vader lexicon once
nltk.download('vader_lexicon')

app = Flask(__name__)
analyzer = SentimentIntensityAnalyzer()

# ---------------- Helper Functions ----------------

def clean_text(text):
    """Remove emojis and non-ASCII characters, lowercase text."""
    text = re.sub(r'[^\x00-\x7F]+',' ', text)
    return text.lower().strip()

def translate_text(text):
    """Translate text to English if needed."""
    try:
        return GoogleTranslator(source='auto', target='en').translate(text)
    except:
        return text

def get_sentiment(text):
    """Return sentiment category based on compound score."""
    score = analyzer.polarity_scores(text)
    compound = score['compound']
    if compound >= 0.02:
        return "Positive"
    elif compound <= -0.02:
        return "Negative"
    else:
        return "Neutral"

def analyze_comments(comments):
    """Analyze comments and categorize into sentiments."""
    sentiments = {"positive": [], "negative": [], "neutral": []}
    for c in comments:
        translated = translate_text(str(c))
        cleaned = clean_text(translated)
        sentiment = get_sentiment(cleaned)
        if sentiment == "Positive":
            sentiments["positive"].append(cleaned)
        elif sentiment == "Negative":
            sentiments["negative"].append(cleaned)
        else:
            sentiments["neutral"].append(cleaned)
    return sentiments

def save_csv(sentiments):
    """Save each sentiment category into separate CSV."""
    for key, filename in [("positive","positive_comments.csv"),
                          ("negative","negative_comments.csv"),
                          ("neutral","neutral_comments.csv")]:
        df = pd.DataFrame(sentiments[key], columns=["Comment"])
        df.to_csv(os.path.join("static", filename), index=False)

def generate_wordcloud(text, filename):
    wc = WordCloud(width=800, height=400, background_color="white").generate(text)
    wc.to_file(os.path.join("static", filename))

def generate_bar_chart(sentiments):
    counts = [len(sentiments["positive"]), len(sentiments["negative"]), len(sentiments["neutral"])]
    plt.figure(figsize=(6,4))
    plt.bar(["Positive","Negative","Neutral"], counts, color=["green","red","gray"])
    plt.ylabel("Number of Comments")
    plt.tight_layout()
    plt.savefig(os.path.join("static","sentiment_bar.png"))
    plt.close()

# ---------------- Routes ----------------

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        # Clear old files
        os.makedirs("static", exist_ok=True)
        for f in ["positive_comments.csv", "negative_comments.csv", "neutral_comments.csv",
                  "positive_wordcloud.png", "sentiment_bar.png"]:
            path = os.path.join("static", f)
            if os.path.exists(path):
                os.remove(path)
        return render_template("index.html")

    # ------------------- Handle POST -------------------
    comments = []

    # 1. Direct input (multiple lines supported)
    user_comments = request.form.get("comment_text")
    if user_comments and user_comments.strip():
        comments.extend([line.strip() for line in user_comments.split("\n") if line.strip()])

    # 2. File upload (add along with typed input)
    file = request.files.get("file")
    if file and file.filename != "":
        filename = file.filename.lower()
        try:
            if filename.endswith(".csv"):
                df = pd.read_csv(file)
            elif filename.endswith(".xlsx") or filename.endswith(".xls"):
                df = pd.read_excel(file)
            elif filename.endswith(".txt"):
                lines = file.read().decode('utf-8').splitlines()
                df = pd.DataFrame(lines, columns=["Comment"])
            else:
                return "Unsupported file format!"
        except Exception as e:
            return f"Error reading file: {e}"

        # Detect comment column
        comment_col = None
        for col in df.columns:
            if "feedback" in col.lower() or "comment" in col.lower():
                comment_col = col
                break
        if not comment_col:
            return "No comment column found in the file!"

        file_comments = df[comment_col].dropna().tolist()
        comments.extend(file_comments)

    # ------------------- Validation -------------------
    if not comments:
        return "No comment or file uploaded!"

    # ------------------- Sentiment Analysis -------------------
    sentiments = analyze_comments(comments)
    save_csv(sentiments)

    # WordCloud for positive comments
    if sentiments["positive"]:
        positive_text = " ".join(sentiments["positive"])
        generate_wordcloud(positive_text, "positive_wordcloud.png")

    # Bar chart
    generate_bar_chart(sentiments)

    return render_template("results.html",
                           pos_comments=sentiments["positive"],
                           neg_comments=sentiments["negative"],
                           neu_comments=sentiments["neutral"])

@app.route("/download/<sentiment>")
def download(sentiment):
    filename = f"{sentiment}_comments.csv"
    filepath = os.path.join("static", filename)
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True)
    else:
        return "File not found"

# ---------------- Main ----------------

if __name__ == "__main__":
    os.makedirs("static", exist_ok=True)
    app.run(debug=True)

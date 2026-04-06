from flask import Flask, render_template, request
import whisper
from transformers import pipeline
import os

app = Flask(__name__)

# Load AI Models
whisper_model = whisper.load_model("base")
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =====================
# AI FUNCTIONS
# =====================

def transcribe_audio(filepath):
    result = whisper_model.transcribe(filepath)
    return result["text"]


def summarize_text(text):
    if len(text) > 1000:
        text = text[:1000]

    summary = summarizer(text, max_length=130, min_length=40, do_sample=False)
    return summary[0]['summary_text']


# 🔥 UPDATED ACTION EXTRACTOR (NO SPACY - WORKS EVERYWHERE)
def extract_actions(text):
    sentences = text.split(".")
    actions = []

    keywords = ["will", "should", "need to", "must", "have to", "plan to"]

    for sentence in sentences:
        for word in keywords:
            if word in sentence.lower():
                actions.append(sentence.strip())
                break

    return actions


# =====================
# ROUTES
# =====================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/process', methods=['POST'])
def process():
    file = request.files['file']
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    transcript = transcribe_audio(filepath)
    summary = summarize_text(transcript)
    actions = extract_actions(transcript)

    return render_template(
        'index.html',
        transcript=transcript,
        summary=summary,
        actions=actions
    )


# =====================
# RUN APP
# =====================

if __name__ == '__main__':
    app.run(debug=True)
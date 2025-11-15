# app.py
# MILTRANS: Context-Aware AI Translation Engine for Military SOPs
# Edit this file in Spyder, save as app.py, then run:  streamlit run app.py

import os
import re
import numpy as np
from io import BytesIO
from PIL import Image

import streamlit as st
import requests
from bs4 import BeautifulSoup

from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

import easyocr

from transformers import pipeline

import speech_recognition as sr
from pydub import AudioSegment
from pydub.utils import which
from audio_recorder_streamlit import audio_recorder

from pymongo import MongoClient
from pymongo.server_api import ServerApi


# ---------------------------
# Configure pydub to use ffmpeg
# ---------------------------
ffmpeg_path = which("ffmpeg")
AUDIO_ENABLED = ffmpeg_path is not None

if AUDIO_ENABLED:
    AudioSegment.converter = ffmpeg_path
else:
    st.sidebar.warning("⚠ FFmpeg not found. Audio features disabled. Install FFmpeg to enable audio processing.")


# ---------------------------
# Streamlit Page Config
# ---------------------------
st.set_page_config(page_title="MILTRANS: Hindi → Multi‑Lang Translator", page_icon="🌐", layout="wide")
st.title("MILTRANS: Context-Aware AI Translation Engine for Military SOPs")


# ---------------------------
# MongoDB Connection (secrets or env)
# ---------------------------
# Preferred: put your connection string in .streamlit/secrets.toml under:
# [mongodb]
# uri = "mongodb+srv://<user>:<pass>@<cluster-url>/?retryWrites=true&w=majority&appName=<AppName>"
MONGODB_URI = None
try:
    MONGODB_URI = st.secrets["mongodb"]["uri"]
except Exception:
    MONGODB_URI = os.getenv("MONGODB_URI", None)

client = None
collection = None

if MONGODB_URI:
    try:
        client = MongoClient(MONGODB_URI, server_api=ServerApi('1'))
        client.admin.command('ping')
        st.sidebar.success("✅ Connected to MongoDB")
        db = client["translations_db"]
        collection = db["translations"]
    except Exception as e:
        st.sidebar.error(f"❌ MongoDB connection failed: {e}")
else:
    st.sidebar.info("ℹ No MongoDB URI detected. Add it to .streamlit/secrets.toml or set env var MONGODB_URI.")


def save_translation(source_text, translated_text, source_lang="hi", target_lang="en"):
    """Save translation to MongoDB if it doesn't already exist."""
    if collection is None:
        return None
    existing_doc = collection.find_one({
        "source_text": source_text,
        "source_lang": source_lang,
        "target_lang": target_lang
    })
    if existing_doc:
        st.sidebar.info(f"ℹ Translation for {target_lang} already exists in DB.")
        return existing_doc
    new_doc = {
        "source_text": source_text,
        "translated_text": translated_text,
        "source_lang": source_lang,
        "target_lang": target_lang
    }
    collection.insert_one(new_doc)
    st.sidebar.success(f"✅ Saved new translation ({target_lang}) to DB.")
    return new_doc


# ---------------------------
# Supported Languages (NLLB codes)
# ---------------------------
LANGUAGES = {
    "English": "eng_Latn",
    "Kannada": "kan_Knda",
    "Tamil": "tam_Taml",
    "Telugu": "tel_Telu",
    "Marathi": "mar_Deva",
    "Malayalam": "mal_Mlym",
    "Odia": "ory_Orya",
    "Punjabi": "pan_Guru",
    "Urdu": "urd_Arab",
    "Gujarati": "guj_Gujr",
    "Assamese": "asm_Beng",
    "Bhojpuri": "bho_Deva",
    "Chhattisgarhi": "hne_Deva",
    "Magahi": "mag_Deva",
    "Maithili": "mai_Deva",
    "Nepali": "npi_Deva",
    "Manipuri (Meitei)": "mni_Beng"
}

# ---------------------------
# Sidebar - select multiple target languages
# ---------------------------
target_languages = st.sidebar.multiselect(
    "Select target languages:",
    options=list(LANGUAGES.keys()),
    default=["English"]
)

# Ensure English is always included
if "English" not in target_languages:
    target_languages.insert(0, "English")


# ---------------------------
# Initialize EasyOCR Reader
# ---------------------------
@st.cache_resource
def _init_reader():
    # EasyOCR uses ISO-639-1 codes; 'hi' for Hindi
    return easyocr.Reader(['hi'])

reader = _init_reader()


# ---------------------------
# Hindi Normalizer
# ---------------------------
factory = IndicNormalizerFactory()
normalizer = factory.get_normalizer("hi")

def normalize_hindi(text: str) -> str:
    if not text:
        return ""
    return normalizer.normalize(text)


# ---------------------------
# Load translator
# ---------------------------
@st.cache_resource(show_spinner=False)
def load_nllb_translator(src_code: str, tgt_code: str):
    # This will download the model on first run; it can take a few minutes.
    return pipeline(
        "translation",
        model="facebook/nllb-200-distilled-600M",
        src_lang=src_code,
        tgt_lang=tgt_code
    )


def translate_text(text: str, tgt_lang_code: str) -> str:
    translator = load_nllb_translator("hin_Deva", tgt_lang_code)
    result = translator(text)
    return result[0]["translation_text"]


# ---------------------------
# OCR Function
# ---------------------------
def extract_text_from_image(image_file) -> str:
    img = Image.open(image_file).convert("RGB")
    result = reader.readtext(np.array(img), detail=0)
    text = " ".join(result).strip()
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'[^\w\s\.,;!?-]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text


# ---------------------------
# Web scraping
# ---------------------------
def extract_text_from_url(url: str) -> str:
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")
        paragraphs = soup.find_all("p")
        text = " ".join([p.get_text(" ", strip=True) for p in paragraphs])
        text = re.sub(r'\n+', ' ', text)
        text = re.sub(r'[^\w\s\.,;!?-]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    except Exception as e:
        return f"Error extracting text: {e}"


# ---------------------------
# Audio to text
# ---------------------------
def extract_text_from_audio(audio_file) -> str:
    recognizer = sr.Recognizer()
    try:
        audio_segment = AudioSegment.from_file(audio_file)
        wav_io = BytesIO()
        audio_segment.export(wav_io, format="wav")
        wav_io.seek(0)
        with sr.AudioFile(wav_io) as source:
            audio_data = recognizer.record(source)
            if len(audio_data.frame_data) == 0:
                return "Error: No speech detected in the audio."
            try:
                return recognizer.recognize_google(audio_data, language="hi-IN")
            except sr.UnknownValueError:
                return "Error: Could not understand audio."
            except sr.RequestError as e:
                return f"Error: Google Speech Recognition request failed; {e}"
    except Exception as e:
        return f"Error extracting text from audio: {e}"


# ---------------------------
# UI - Input selection
# ---------------------------
available_inputs = ["Text", "File (.txt)", "Image", "Web URL"]
if AUDIO_ENABLED:
    available_inputs.append("Audio")

input_type = st.radio(
    "Choose input type:",
    available_inputs,
    index=0,
    horizontal=True
)

if "text_input" not in st.session_state:
    st.session_state.text_input = ""
if "editable_text" not in st.session_state:
    st.session_state.editable_text = ""

hindi_text = ""

if input_type == "Text":
    st.session_state.text_input = st.text_area(
        "Enter Hindi text:",
        value=st.session_state.text_input,
        height=150
    )
    hindi_text = st.session_state.text_input

elif input_type == "File (.txt)":
    uploaded_file = st.file_uploader("Upload Hindi text file", type=["txt"])
    if uploaded_file:
        extracted_text = uploaded_file.read().decode("utf-8", errors="ignore")
        st.session_state.editable_text = st.text_area(
            "Edit extracted text:",
            value=extracted_text,
            height=150
        )
        hindi_text = st.session_state.editable_text

elif input_type == "Image":
    uploaded_image = st.file_uploader("Upload image with Hindi text", type=["png", "jpg", "jpeg"])
    if uploaded_image:
        extracted_text = extract_text_from_image(uploaded_image)
        st.session_state.editable_text = st.text_area(
            "Edit extracted text:",
            value=extracted_text,
            height=150
        )
        hindi_text = st.session_state.editable_text

elif input_type == "Web URL":
    url_input = st.text_input("Enter Web URL:")
    if url_input:
        extracted_text = extract_text_from_url(url_input)
        st.session_state.editable_text = st.text_area(
            "Edit extracted text:",
            value=extracted_text,
            height=150
        )
        hindi_text = st.session_state.editable_text

elif input_type == "Audio" and AUDIO_ENABLED:
    st.info("Upload an audio file or record from mic.")
    audio_option = st.radio("Audio input type:", ["Upload File", "Record from Mic"], index=0, horizontal=True)

    if audio_option == "Upload File":
        uploaded_audio = st.file_uploader("Upload audio (mp3/wav)", type=["mp3", "wav"])
        if uploaded_audio:
            extracted_text = extract_text_from_audio(uploaded_audio)
            st.session_state.editable_text = st.text_area(
                "Edit extracted text:",
                value=extracted_text,
                height=150
            )
            hindi_text = st.session_state.editable_text

    elif audio_option == "Record from Mic":
        audio_bytes = audio_recorder()
        if audio_bytes:
            audio_file = BytesIO(audio_bytes)
            extracted_text = extract_text_from_audio(audio_file)
            st.session_state.editable_text = st.text_area(
                "Edit extracted text:",
                value=extracted_text,
                height=150
            )
            hindi_text = st.session_state.editable_text


# ---------------------------
# Translate Button
# ---------------------------
if st.button("Translate"):
    if hindi_text.strip():
        normalized_text = normalize_hindi(hindi_text)

        translations = {}
        for lang in target_languages:
            with st.spinner(f"Translating to {lang}..."):
                try:
                    translated_text = translate_text(normalized_text, LANGUAGES[lang])
                except Exception as e:
                    translated_text = f"[Translation error: {e}]"
                translations[lang] = translated_text
                # save to DB if available
                save_translation(normalized_text, translated_text, "hi", lang)

        st.subheader("✅ Translated Texts:")
        for lang, text in translations.items():
            st.markdown(f"**{lang}:** {text}")

        # Download Button
        download_data = f"Original Hindi Text:\n{normalized_text}\n\n"
        for lang, text in translations.items():
            download_data += f"{lang}:\n{text}\n\n"

        st.download_button(
            label="⬇ Download All Translations",
            data=download_data.encode("utf-8"),
            file_name="translations.txt",
            mime="text/plain"
        )

    else:
        st.warning("Please provide text input.")

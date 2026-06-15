from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from pathlib import Path
import numpy as np
import librosa
import pickle
import tensorflow as tf
from PIL import Image
import joblib
import tempfile
import cv2
import torch
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor

# ================= RAG IMPORTS =================
from rag import (
    load_vector_db,
    load_embedding_model,
    load_generation_model,
    retrieve_candidates,
    build_legal_context,
    generate_answer
)

# ================= APP =================
app = FastAPI(title="Egyptian Law – AI Hub")

# ================= CORS =================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= PATHS =================
BASE_DIR = Path(__file__).resolve().parent.parent

# ================= LOAD RAG MODELS =================
print("⏳ Loading Legal Brain...")
index, metadata = load_vector_db()
emb_model = load_embedding_model()
gen_model = load_generation_model("gemma3:4b")
print("✅ Legal RAG Ready!")

# ================= RAG API =================
class LegalQuery(BaseModel):
    question: str

@app.post("/ask")
async def handle_query(query: LegalQuery):
    candidates = retrieve_candidates(
        query.question, index, metadata, emb_model
    )
    context = build_legal_context(candidates)
    answer = generate_answer(
        gen_model, context, query.question, candidates
    )

    return {
        "answer": answer,
        "sources": candidates
    }

# =====================================================
# =============== AUDIO DEEPFAKE PART =================
# =====================================================

MODEL_PATH = r"D:\Graduation Project\src\chat_1\audio\best_wav2vec_model (1).pth"
#SCALER_PATH = r"D:\Graduation Project\src\chat_1\audio\audio_scaler.pkl"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")

audio_model = Wav2Vec2ForSequenceClassification.from_pretrained(
    "facebook/wav2vec2-base",
    num_labels=2
)

state_dict = torch.load(MODEL_PATH, map_location=device)
audio_model.load_state_dict(state_dict)
audio_model.to(device)
audio_model.eval()

#audio_scaler = joblib.load(SCALER_PATH)

MAX_LEN = 16000 * 3  # 3 sec

def preprocess_audio(audio_path):
    audio, sr = librosa.load(audio_path, sr=16000)

    if len(audio) > MAX_LEN:
        audio = audio[:MAX_LEN]
    else:
        audio = np.pad(audio, (0, MAX_LEN - len(audio)))

    inputs = processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt"
    )

    return inputs.input_values.to(device)


@app.post("/detect-audio")
async def detect_audio(file: UploadFile = File(...)):

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        audio_path = tmp.name

    try:
        inputs = preprocess_audio(audio_path)

        with torch.no_grad():
            outputs = audio_model(inputs).logits
            probs = torch.softmax(outputs, dim=1)
            pred = torch.argmax(probs, dim=1).item()
            confidence = probs.max().item()

        return {
            "result": "Fake" if pred == 1 else "Real",
            "confidence": round(confidence * 100, 2),
            "disclaimer": "AI-assisted forensic analysis – not a final legal judgment"
        }

    except Exception as e:
        return {"error": str(e)}


# =====================================================
# =============== IMAGE DEEPFAKE PART =================
# =====================================================

IMAGE_MODEL_PATH = r"D:\Graduation Project\src\chat_1\Image\best_pretrained_model2.h5"

image_model = tf.keras.models.load_model(IMAGE_MODEL_PATH)

def preprocess_image(image_file):
    img = Image.open(image_file).convert("RGB")
    img = img.resize((224, 224))

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

@app.post("/detect-image")
async def detect_image(file: UploadFile = File(...)):
    image = preprocess_image(file.file)

    prediction = image_model.predict(image)[0][0]

    if prediction >= 0.5:
        result = "Real"
        confidence = prediction
    else:
        result = "Fake"
        confidence = 1 - prediction

    return {
        "result": result,
        "confidence": round(float(confidence) * 100, 2),
        "disclaimer": "AI-assisted forensic analysis – not a final legal judgment"
    }

# =====================================================
# =============== VIDEO DEEPFAKE PART ==================
# =====================================================

face_cascade = cv2.CascadeClassifier(r"D:\Graduation Project\src\chat_1\Videos\haarcascade_profileface.xml")

def extract_video_frames(video_path, step=10, target_size=(224, 224)):
    cap = cv2.VideoCapture(video_path)
    frames = []

    while cap.isOpened():
        frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )

            if len(faces) > 0:
                x, y, w, h = faces[0]  
                face_img = frame[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, target_size)
                face_img = face_img / 255.0
                frames.append(face_img)
            else:
                continue

    cap.release()
    return np.array(frames)


@app.post("/detect-video")
async def detect_video(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(await file.read())
        video_path = tmp.name

    frames = extract_video_frames(video_path)

    if len(frames) == 0:
        return {"error": "No frames extracted"}

    predictions = image_model.predict(frames)

    avg_pred = np.mean(predictions)

    if avg_pred >= 0.5:
        result = "Real"
        confidence = avg_pred
    else:
        result = "Fake"
        confidence = 1 - avg_pred

    return {
        "result": result,
        "confidence": round(float(confidence) * 100, 2),
        "frames_used": len(frames),
        "disclaimer": "AI-assisted forensic analysis – not a final legal judgment"
    }

# ================= RUN =================
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import dlib
import face_recognition
from deepface import DeepFace
from fer.fer import FER
import time, psutil, os
import streamlit as st
import matplotlib as plt
from huggingface_hub import hf_hub_download
from keras.models import load_model
from ultralytics import YOLO
import os
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


_detector = None  # detector для mediapipe
_cascade = None # haar cascade
_detector_FER = FER(mtcnn=False) # detector для FER
_dlib_hog_detector = None # dlib hog 
_dlib_cnn_detector = None # dlib cnn 
_yolo_face_model = None

# ДЕТЕКЦИЯ ЛИЦ

# Каскады Хаара
def _get_cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    return _cascade


def detect_haar(image, scale_factor=1.1, min_neighbors=5, min_size=(30, 30)):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    cascade = _get_cascade()
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    return [(int(x), int(y), int(x + w), int(y + h)) for (x, y, w, h) in faces]

# MediaPipe
def _get_detector(model_path: str, min_confidence: float = 0.5):
    global _detector
    if _detector is None:
        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=min_confidence,
        )
        _detector = mp.tasks.vision.FaceDetector.create_from_options(options)
    return _detector


def detect_mediapipe(image, model_path="blaze_face_full_range.tflite"):
    detector = _get_detector(model_path)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    if not result.detections:
        return []

    h, w, _ = image.shape
    boxes = []
    for det in result.detections:
        bbox = det.bounding_box
        x1 = int(bbox.origin_x)
        y1 = int(bbox.origin_y)
        x2 = int(bbox.origin_x + bbox.width)
        y2 = int(bbox.origin_y + bbox.height)
        boxes.append((x1, y1, x2, y2))
    return boxes

# Face recognition
def detect_face_recognition(image, model="hog", number_of_times_to_upsample=1): 
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(
        rgb, number_of_times_to_upsample=number_of_times_to_upsample, model=model
    )
    return [(int(l), int(t), int(r), int(b)) for (t, r, b, l) in locations]

# Dlib
def _get_dlib_hog(): # Загрузка детектора hog
    global _dlib_hog_detector
    if _dlib_hog_detector is None:
        _dlib_hog_detector = dlib.get_frontal_face_detector()
    return _dlib_hog_detector


def _get_dlib_cnn(model_path: str = "mmod_human_face_detector.dat"): # Загрузка детектора cnn
    global _dlib_cnn_detector
    if _dlib_cnn_detector is None:
        if not os.path.exists(model_path):
            # скачать один раз с dlib.net
            raise FileNotFoundError(
                f"Не найден файл {model_path}. Скачайте его с "
                "http://dlib.net/files/mmod_human_face_detector.dat.bz2 "
                "и распакуйте рядом со скриптом."
            )
        _dlib_cnn_detector = dlib.cnn_face_detection_model_v1(model_path)
    return _dlib_cnn_detector

def detect_dlib(image, upsampling=1, use_cnn=False, cnn_threshold=0.0):
    # upsampling: 0 — быстро, 1 — точнее (стандарт), 2 — очень медленно
    # use_cnn: True — CNN-детектор (точнее, но нужен файл модели и GPU желателен)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if use_cnn: # Использование модели cnn
        detector = _get_dlib_cnn()
        rects = detector(rgb, upsampling)
        boxes = [
            (r.rect.left(), r.rect.top(), r.rect.right(), r.rect.bottom())
            for r in rects if r.confidence >= cnn_threshold
        ]
    else: # Использование модели hog
        detector = _get_dlib_hog()
        rects = detector(rgb, upsampling)
        boxes = [(r.left(), r.top(), r.right(), r.bottom()) for r in rects]

    return boxes

# YOLO-face

def _get_yolo_face_model(model_path="yolov8n-face.pt"):
    global _yolo_face_model
    if _yolo_face_model is None:
        _yolo_face_model = YOLO(model_path)
    return _yolo_face_model

def detect_yolo_face(image, conf=0.25, imgsz=640):

    model = _get_yolo_face_model()
    results = model.predict(image, conf=conf, imgsz=imgsz, verbose=False)
    
    boxes = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes.append((int(x1), int(y1), int(x2), int(y2)))
    return boxes

# ЭМОЦИИ: (эмоция, уверенность) 

# Deepface
def emotion_deepface(image, face_box):
    x1, y1, x2, y2 = map(int, face_box)
    h, w = image.shape[:2]
    x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None, 0.0
    
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None, 0.0
    
    result = DeepFace.analyze(crop, actions=['emotion'], enforce_detection=False)
    emotions = result[0]['emotion']
    dominant = result[0]['dominant_emotion']
    confidence = float(emotions.get(dominant, 0.0))
    return dominant, confidence                  

# Fer
def emotion_fer(image, face_box):

    x1, y1, x2, y2 = map(int, face_box)
    h, w = image.shape[:2]
    
    # Проверка границ: обрезка до допустимого диапазона изображения
    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))
    
    if x2 <= x1 or y2 <= y1:
        return None, 0.0
    
    crop = image[y1:y2, x1:x2]
    
    # Повторно проверяем размер обрезанного изображения
    if crop.size == 0:
        return None, 0.0
    
    result = _detector_FER.detect_emotions(crop)
    if not result:
        return None, 0.0
    
    emotions = result[0]['emotions']
    dominant = max(emotions, key=emotions.get)
    confidence = float(emotions[dominant]) * 100
    return dominant, confidence
                      
_emotion_vit_model = None
_emotion_vit_processor = None  #своя cnn

EMOTION_CNN_LABELS = {0: "angry", 1: "disgust", 2: "fear", 3: "happy",
                      4: "neutral", 5: "sad", 6: "surprise"}



# Сверточная сеть для определения эмоций
def _get_emotion_vit():
    global _emotion_vit_model, _emotion_vit_processor
    if _emotion_vit_model is None:
        model_name = "kertys/vit-fer2013-emotion"
        _emotion_vit_processor = AutoImageProcessor.from_pretrained(model_name)
        _emotion_vit_model = AutoModelForImageClassification.from_pretrained(
            model_name, device_map="auto"
        )
        _emotion_vit_model.eval()
    return _emotion_vit_processor, _emotion_vit_model


def emotion_cnn(image, face_box):

    x1, y1, x2, y2 = map(int, face_box)
    h, w = image.shape[:2]
    x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None, 0.0

    # Вырезание области лица и преобразование BGR -> RGB
    crop = image[y1:y2, x1:x2]
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    # Предобработка через AutoImageProcessor
    processor, model = _get_emotion_vit()
    inputs = processor(images=crop_rgb, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Инференс
    with torch.no_grad():
        logits = model(**inputs).logits

    # Softmax для получения вероятностей
    probs = torch.softmax(logits, dim=-1)[0]
    idx = int(torch.argmax(probs).item())
    confidence = float(probs[idx].item()) * 100

    # Получить название метки из конфигурации модели
    label = model.config.id2label.get(idx, str(idx))

    return label, confidence


# Результаты
def benchmark(detector_fn, emotion_fn, image, ground_truth=None):
    process = psutil.Process(os.getpid())
    ram_before = process.memory_info().rss / 1024 / 1024

    start = time.perf_counter()
    faces = detector_fn(image)
    detect_time = (time.perf_counter() - start) * 1000

    if not faces:
        return {"detect_ms": detect_time, "faces": 0}

    start = time.perf_counter()
    emotion, confidence = emotion_fn(image, faces[0])
    emotion_time = (time.perf_counter() - start) * 1000

    ram_after = process.memory_info().rss / 1024 / 1024
    cpu = process.cpu_percent(interval=0.1)

    return {
        "detect_ms": round(detect_time, 2),
        "emotion_ms": round(emotion_time, 2),
        "total_ms": round(detect_time + emotion_time, 2),
        "ram_delta_mb": round(ram_after - ram_before, 2),
        "cpu_percent": cpu,
        "emotion": emotion,
        "confidence": round(confidence, 4),
        "correct": (emotion == ground_truth) if ground_truth else None
    }

# Цвета рамок по эмоциям
EMOTION_COLORS = {
    "happy": (0, 255, 0),
    "sad": (255, 0, 0),
    "angry": (0, 0, 255),
    "neutral": (255, 255, 0),
    "surprise": (0, 255, 255),
    "fear": (128, 0, 128),
    "disgust": (0, 128, 255),
}

# Отрисовка результатов на изображении
def draw_faces(image, faces, emotions, confidences=None):
    vis = image.copy()

    if confidences is None:
        confidences = [None] * len(faces)
    for (x1, y1, x2, y2), emotion, conf in zip(faces, emotions, confidences):
        color = EMOTION_COLORS.get(str(emotion).lower(), (0, 255, 0))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        if emotion:
            label = f"{emotion} {conf:.2f}" if conf is not None else str(emotion)
        else:
            label = "Не распознано"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(vis, (x1-1, y1 - th - 5), (x1 + tw - 7, y1), color, -1)
        cv2.putText(vis, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
    return vis



# Словари выбора
DETECTORS = {
    "Haar": detect_haar,
    "MediaPipe": detect_mediapipe,
    "FaceRecognition (HOG)": lambda img: detect_face_recognition(img, model="hog"),
    "FaceRecognition (CNN)": lambda img: detect_face_recognition(img, model="cnn"),
    "dlib (HOG)": lambda img: detect_dlib(img, use_cnn=False),
    "dlib (CNN)": lambda img: detect_dlib(img, use_cnn=True),
    "YOLO-face": detect_yolo_face
}
EMOTIONS = {
    "DeepFace": emotion_deepface, 
    "FER": emotion_fer,
    "CNN (FER-2013)": emotion_cnn
}

# Интерфейс
st.title("Программа распознавания эмоций")
uploaded = st.file_uploader("Загрузите изображение", type=["jpg", "jpeg", "png"])
detector_choice = st.selectbox("Детектор лица", list(DETECTORS.keys()))
emotion_choice = st.selectbox("Модель эмоций", list(EMOTIONS.keys()))

if uploaded and st.button("Запустить"):
    file_bytes = np.frombuffer(uploaded.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    results = []
    emotions = []
    confidences = []
    
    detector_fn = DETECTORS[detector_choice]
    emotion_fn = EMOTIONS[emotion_choice]

    # Прогрев выбранных моделей
    with st.spinner("Прогрев моделей..."):
        try:
            warm_faces = detector_fn(image)
            if warm_faces:
                emotion_fn(image, warm_faces[0])
        except Exception as e:
            st.warning(f"Прогрев не удался: {e}")

    process = psutil.Process(os.getpid())
    ram_before = process.memory_info().rss / 1024 / 1024




    # Детекция
    start = time.perf_counter()
    faces = DETECTORS[detector_choice](image)
    detect_ms = (time.perf_counter() - start) * 1000

    if not faces:
        st.warning("Лица не найдены — попробуйте другой детектор или изображение.")
    else:
        for i, face_box in enumerate(faces):
            start = time.perf_counter()
            emotion, confidence = EMOTIONS[emotion_choice](image, face_box)  
            emotion_ms = (time.perf_counter() - start) * 1000

            emotions.append(emotion)
            confidences.append(confidence)             

            ram_after = process.memory_info().rss / 1024 / 1024
            cpu = process.cpu_percent(interval=0.1)

            results.append({
                "face_id": i,
                "detector": detector_choice,
                "emotion_model": emotion_choice,
                "detect_ms": round(detect_ms, 2),
                "emotion_ms": round(emotion_ms, 2),
                "total_ms": round(detect_ms + emotion_ms, 2),
                "ram_delta_mb": round(ram_after - ram_before, 2),
                "cpu_percent": cpu,
                "emotion": emotion,
                "confidence": round(confidence, 4),     
            })

        vis = draw_faces(image, faces, emotions, confidences)
        st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
                 caption=f"Найдено лиц: {len(faces)}  |  детектор: {detector_choice}, эмоции: {emotion_choice}",
                 width='stretch')

        df = pd.DataFrame(results)
        st.dataframe(df)
        st.bar_chart(df.set_index("face_id")[["detect_ms", "emotion_ms"]])

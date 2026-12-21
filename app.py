import json
import os
import re

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import cv2
import numpy as np
from PIL import Image
import streamlit as st
from ultralytics import YOLO
from google import genai
from google.genai import types
from google.genai.errors import APIError

st.set_page_config(page_title="Araç Tanıma", page_icon="🚗", layout="wide")
st.title("🚗 Araç Tanıma & Piyasa Analiz Asistanı")
st.caption(
    "YOLO (Kırpma) + Gemini Vision (Plaka Koordinatı & Renk) + OpenCV (Blur,"
    " Netlik, HSV, CLAHE & Kaporta Haritası) + Gemini 3.5 Flash-Lite"
)

api_key = os.environ.get("GEMINI_API_KEY", "")
with st.sidebar:
    st.header("Ayarlar")
    if not api_key:
        api_key = st.text_input("Gemini API Key", type="password")
    else:
        st.success("API Key ortamdan okundu ✓")
    st.divider()
    st.subheader("Görüntü İşleme Ayarları")
    enable_plate_blur = st.checkbox("Gemini ile plaka bul ve gizle", value=True)
    blur_strength = st.slider(
        "Bulanıklık şiddeti", min_value=15, max_value=85, value=41, step=2
    )
    show_plate_boxes = st.checkbox("Plaka kutusunu çiz (debug)", value=True)
    enable_clahe = st.checkbox("CLAHE ışık/kontrast iyileştirme", value=False)
    clahe_clip = st.slider(
        "CLAHE gücü", min_value=1.0, max_value=3.0, value=1.8, step=0.2
    )
    st.divider()
    st.subheader("Kaporta Ön Kontrol")
    enable_body_map = st.checkbox(
        "Çizik & lokal kontrast haritası", value=True
    )
    body_kernel_size = st.slider(
        "Morfolojik çekirdek boyutu", min_value=9, max_value=31, value=17, step=2
    )
    body_sens = st.slider(
        "Hassasiyet eşiği", min_value=20, max_value=80, value=42, step=2
    )


@st.cache_resource
def load_yolo():
    return YOLO("yolov8n.pt")


def apply_clahe(bgr_img, clip_limit=1.8):
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l_enhanced, a, b)), cv2.COLOR_LAB2BGR)


def detect_plate_and_color_gemini(client, bgr_img):
    """Tek bir Gemini çağrısında hem plaka kutularını hem araç rengini alır."""
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    prompt = (
        "Bu araç fotoğrafındaki görünür plaka(ların) sınır kutularını ve aracın ana gövde rengini bul. "
        "Sadece şu JSON formatında yanıt ver: "
        '{"plates": [[ymin, xmin, ymax, xmax]], "color": "Siyah"} '
        "Koordinatlar 0-1000 arası tam sayı olsun. Plaka yoksa plates boş liste olsun. "
        "Renk tek/iki kelime Türkçe olsun (örn: Siyah, Beyaz, Gri, Gümüş, Kırmızı, Bordo, Lacivert, Mavi, Yeşil, Sarı)."
    )

    try:
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[pil_img, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        raw = (res.text or "").strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0) if match else raw)
        plates = data.get("plates", [])
        color = str(data.get("color", "")).strip() or "Belirsiz"

        h, w = bgr_img.shape[:2]
        boxes = []
        for box in plates:
            if isinstance(box, (list, tuple)) and len(box) == 4:
                ymin, xmin, ymax, xmax = [int(v) for v in box]
                x1 = max(0, min(w - 1, int(xmin * w / 1000.0)))
                y1 = max(0, min(h - 1, int(ymin * h / 1000.0)))
                x2 = max(0, min(w, int(xmax * w / 1000.0)))
                y2 = max(0, min(h, int(ymax * h / 1000.0)))
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2))
        return boxes, color
    except Exception:
        return [], ""


def blur_boxes(bgr_img, boxes, blur_ksize=41, draw_boxes=False):
    out = bgr_img.copy()
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    for (x1, y1, x2, y2) in boxes:
        bw, bh = x2 - x1, y2 - y1
        px, py = int(bw * 0.06), int(bh * 0.12)
        bx1, by1 = max(0, x1 - px), max(0, y1 - py)
        bx2, by2 = min(out.shape[1], x2 + px), min(out.shape[0], y2 + py)
        patch = out[by1:by2, bx1:bx2]
        if patch.size > 0:
            max_k = min(k, max(3, (min(patch.shape[0], patch.shape[1]) // 2) * 2 + 1))
            if max_k % 2 == 0:
                max_k -= 1
            out[by1:by2, bx1:bx2] = cv2.GaussianBlur(patch, (max_k, max_k), 0)
        if draw_boxes:
            cv2.rectangle(out, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
    return out


def analyze_body_contrast_map(car_bgr, plate_boxes, ksize=17, threshold_val=42):
    """
    Top-Hat + Black-Hat morfolojik filtre ile ince çizik/lokal kontrast sapması haritası üretir.
    Plaka, cam/arka plan ve aşırı karanlık lastik/ızgara kenarları maskelenir.
    """
    h, w = car_bgr.shape[:2]
    gray = cv2.cvtColor(car_bgr, cv2.COLOR_BGR2GRAY)
    gray_smooth = cv2.GaussianBlur(gray, (3, 3), 0)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    tophat = cv2.morphologyEx(gray_smooth, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(gray_smooth, cv2.MORPH_BLACKHAT, kernel)
    anomaly = cv2.max(tophat, blackhat)

    # Gövde odak maskesi (üst/alt kenar gürültüsü ve plaka kutuları hariç)
    body_mask = np.zeros((h, w), dtype=np.uint8)
    body_mask[int(h * 0.22) : int(h * 0.86), int(w * 0.08) : int(w * 0.92)] = 255

    for (x1, y1, x2, y2) in plate_boxes:
        px, py = int((x2 - x1) * 0.15), int((y2 - y1) * 0.25)
        cv2.rectangle(
            body_mask,
            (max(0, x1 - px), max(0, y1 - py)),
            (min(w, x2 + px), min(h, y2 + py)),
            0,
            -1,
        )

    masked_anomaly = cv2.bitwise_and(anomaly, anomaly, mask=body_mask)
    norm_map = cv2.normalize(masked_anomaly, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heatmap = cv2.applyColorMap(norm_map, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(car_bgr, 0.62, heatmap, 0.38, 0)

    valid_pixels = int(np.sum(body_mask > 0))
    flagged_pixels = int(np.sum((masked_anomaly >= threshold_val) & (body_mask > 0)))
    ratio_pct = (flagged_pixels / valid_pixels * 100.0) if valid_pixels > 0 else 0.0

    if ratio_pct < 2.0:
        level = "Düşük"
    elif ratio_pct < 7.0:
        level = "Orta"
    else:
        level = "Yüksek"

    return ratio_pct, level, overlay


def detect_dominant_color_hsv(car_bgr):
    """OpenCV HSV tabanlı yedek/karşılaştırma renk tahmini."""
    h, w = car_bgr.shape[:2]
    roi = car_bgr[int(h * 0.30) : int(h * 0.72), int(w * 0.20) : int(w * 0.80)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat, val, hue = hsv[:, :, 1], hsv[:, :, 2], hsv[:, :, 0]

    low_sat = sat < 85
    color_pix = (sat >= 85) & (val > 40)

    counts = {
        "Beyaz / Açık Gri": int(np.sum(low_sat & (val >= 175))),
        "Gri / Gümüş": int(np.sum(low_sat & (val >= 75) & (val < 175))),
        "Siyah / Koyu Füme": int(np.sum(low_sat & (val < 75))),
        "Kırmızı / Bordo": int(np.sum(color_pix & ((hue <= 12) | (hue >= 155)))),
        "Turuncu / Sarı": int(np.sum(color_pix & (hue > 12) & (hue <= 34))),
        "Yeşil": int(np.sum(color_pix & (hue > 34) & (hue <= 85))),
        "Mavi / Lacivert": int(np.sum(color_pix & (hue > 85) & (hue <= 130))),
        "Mor": int(np.sum(color_pix & (hue > 130) & (hue < 155))),
    }
    best_color = max(counts, key=counts.get)
    return best_color if counts[best_color] > 0 else "Belirsiz"


yolo_model = load_yolo()
uploaded_file = st.file_uploader("Bir araç fotoğrafı yükle", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_sig = (
        f"{uploaded_file.name}_{len(file_bytes)}_{enable_clahe}_"
        f"{clahe_clip}_{enable_plate_blur}"
    )

    img_cv = cv2.imdecode(
        np.asarray(bytearray(file_bytes), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if img_cv.shape[1] > 1280:
        s = 1280 / img_cv.shape[1]
        img_cv = cv2.resize(
            img_cv, (1280, int(img_cv.shape[0] * s)), interpolation=cv2.INTER_AREA
        )

    results = yolo_model(img_cv, imgsz=640, verbose=False)[0]
    car_boxes = []
    for box in results.boxes:
        if int(box.cls[0]) in [2, 5, 7] and float(box.conf[0]) > 0.4:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            car_boxes.append(((x2 - x1) * (y2 - y1), x1, y1, x2, y2))

    if car_boxes:
        car_boxes.sort(reverse=True, key=lambda x: x[0])
        _, x1, y1, x2, y2 = car_boxes[0]
        h, w = img_cv.shape[:2]
        px, py = int((x2 - x1) * 0.05), int((y2 - y1) * 0.05)
        cropped = img_cv[
            max(0, y1 - py) : min(h, y2 + py), max(0, x1 - px) : min(w, x2 + px)
        ]
    else:
        cropped = img_cv

    hsv_color = detect_dominant_color_hsv(cropped)
    processed = apply_clahe(cropped, clahe_clip) if enable_clahe else cropped.copy()
    blur_score = cv2.Laplacian(
        cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY), cv2.CV_64F
    ).var()

    if "meta_cache" not in st.session_state:
        st.session_state["meta_cache"] = {}

    plate_boxes = []
    final_color = hsv_color
    if enable_plate_blur and api_key:
        if file_sig not in st.session_state["meta_cache"]:
            client_det = genai.Client(api_key=api_key)
            st.session_state["meta_cache"][file_sig] = (
                detect_plate_and_color_gemini(client_det, cropped)
            )
        plate_boxes, gemini_color = st.session_state["meta_cache"][file_sig]
        if gemini_color and gemini_color != "Belirsiz":
            final_color = gemini_color
        display_cropped = blur_boxes(
            processed, plate_boxes, blur_strength, show_plate_boxes
        )
        plate_text = (
            f"{len(plate_boxes)} plaka gizlendi"
            if plate_boxes
            else "Plaka bulunamadı"
        )
    elif enable_plate_blur and not api_key:
        display_cropped = processed.copy()
        plate_text = "API Key gerekli"
    else:
        display_cropped = processed.copy()
        plate_text = "Gizleme kapalı"

    body_ratio, body_level, body_overlay = analyze_body_contrast_map(
        processed,
        plate_boxes,
        ksize=body_kernel_size,
        threshold_val=body_sens,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Netlik Skoru", f"{blur_score:.1f}")
    m2.metric("Araç Rengi", final_color)
    m3.metric("Plaka Gizleme", plate_text)
    m4.metric("CLAHE", "Açık" if enable_clahe else "Kapalı")
    m5.metric(
        "Kaporta Sapması",
        f"{body_level} (%{body_ratio:.1f})" if enable_body_map else "Kapalı",
    )

    st.caption(
        f"Karşılaştırma — OpenCV HSV: **{hsv_color}** | Gemini: **{final_color}** | "
        "Not: Kaporta haritası çizik/yansıma/kontrast ön-uyarısıdır, kesin ekspertiz değildir."
    )

    if enable_body_map:
        c1, c2, c3 = st.columns(3)
        c1.image(
            cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB),
            caption="Orijinal",
            use_container_width=True,
        )
        c2.image(
            cv2.cvtColor(display_cropped, cv2.COLOR_BGR2RGB),
            caption="İşlenmiş (Plaka Gizli)",
            use_container_width=True,
        )
        c3.image(
            cv2.cvtColor(body_overlay, cv2.COLOR_BGR2RGB),
            caption="Çizik & Lokal Kontrast Haritası",
            use_container_width=True,
        )
    else:
        c1, c2 = st.columns(2)
        c1.image(
            cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB),
            caption="Orijinal",
            use_container_width=True,
        )
        c2.image(
            cv2.cvtColor(display_cropped, cv2.COLOR_BGR2RGB),
            caption="İşlenmiş (Plaka Gizli)",
            use_container_width=True,
        )

    if st.button("Aracı Analiz Et", type="primary"):
        if not api_key:
            st.error("Lütfen sol panelden Gemini API Key gir.")
        else:
            img_pil = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
            body_note = (
                f"OpenCV morfolojik kaporta ön-kontrolü: {body_level} (%{body_ratio:.1f} lokal kontrast/çizik sapması)."
                if enable_body_map
                else "Kaporta ön-kontrolü kapalı."
            )
            prompt = f"""
Bu kırpılmış araç fotoğrafını incele. Tahmini gövde rengi '{final_color}'. {body_note}
Şu başlıklarla kısa, gerçekçi ve net bir rapor yaz:
1. Marka
2. Model / Olası Paket
3. Tahmini Kasa / Model Yılı
4. Görsel İpuçları (far, panjur, jant, gövde)
5. Kaporta / Boya Ön-Uyarısı (yansıma/çizik ihtimalini kısa yorumla, ekspertiz yerine geçmediğini belirt)
6. Türkiye 2. El Piyasa Aralığı (TL)
7. Güven Seviyesi ve Kısa Uyarı
"""
            with st.spinner("Analiz ediliyor..."):
                try:
                    client = genai.Client(api_key=api_key)
                    res = client.models.generate_content(
                        model="gemini-3.5-flash-lite", contents=[img_pil, prompt]
                    )
                    if not res.text:
                        st.warning("Model boş yanıt döndürdü; tekrar dene.")
                    else:
                        st.subheader("Analiz Raporu")
                        st.markdown(res.text)
                except APIError as e:
                    st.error(f"API Hatası: {e.message}")
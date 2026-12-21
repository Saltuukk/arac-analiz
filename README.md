# Araç Tanıma & Piyasa Analiz Asistanı

YOLOv8, OpenCV, Gemini 3.5 Flash-Lite ve Streamlit tabanlı araç tanıma, gizlilik ve ön-analiz uygulaması.

## Özellikler
- **Araç Tespiti ve Kırpma:** YOLOv8 (`yolov8n.pt`) ile sahnedeki ana aracın kırpılması
- **Plaka Gizleme:** Gemini Vision ile koordinat tespiti (`0-1000` JSON) ve OpenCV `GaussianBlur` ile maskeleme
- **Renk ve Netlik Analizi:** OpenCV Laplacian netlik skoru, HSV renk tahmini ve Gemini renk doğrulaması
- **CLAHE İyileştirme:** LAB uzayında isteğe bağlı kontrast/ışık dengeleme
- **Kaporta / Boya Ön Kontrolü:** Top-Hat & Black-Hat morfolojik filtrelerle ince çizik/lokal kontrast ısı haritası (kesin ekspertiz yerine geçmez)
- **Piyasa Raporu:** Marka, model/paket, tahmini yıl, görsel ipuçları ve Türkiye ikinci el piyasa aralığı özeti
powershell -Command "Add-Content -Path README.md -Value \"`r`n## Sınırlar ve Notlar`r`n- Kaporta ön-kontrol haritası yansıma ve lokal kontrast farklarını gösterir; resmi ekspertiz yerine geçmez.`r`n- Piyasa aralıkları görsel tahmine dayalı bilgilendirme amaçlıdır.\""

## Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt
streamlit run app.py
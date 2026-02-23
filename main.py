"""
Araç Hasar Tespit Aracı
OpenCV kenar analizi + Ultralytics YOLO ile birleşik hasar tespiti.
"""

import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Any

# Hasar modeli URL'leri (sırayla denenecek)
HASAR_MODEL_URL = (
    "https://huggingface.co/nezahatkorkmaz/car-damage-level-detection-yolov8/"
    "resolve/main/car-damage.pt"
)
FALLBACK_MODEL = "yolov8n.pt"  # Genel nesne tespiti

# Renkler (BGR): OpenCV = Kırmızı, AI = Yeşil
RENK_OPENCV = (0, 0, 255)
RENK_AI = (0, 255, 0)


def draw_hud(image: np.ndarray, model_name: str, detection_count: int) -> None:
    """
    Industrial HUD overlay: semi-transparent banner with system info.
    Modifies image in-place.
    """
    h, w = image.shape[:2]
    banner_h = 60
    opacity = 0.6

    # Semi-transparent black banner at top
    roi = image[0:banner_h, 0:w].copy()
    overlay = np.zeros_like(roi)
    overlay[:] = (0, 0, 0)
    blended = cv2.addWeighted(overlay, opacity, roi, 1 - opacity, 0)
    image[0:banner_h, 0:w] = blended

    # Left: Title (bold white)
    cv2.putText(
        image,
        "AUTO-VISION AI | AUTOMATED INSPECTION SYSTEM",
        (15, 28),
        cv2.FONT_HERSHEY_DUPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    # Right: Date/Time (YYYY-MM-DD HH:MM)
    dt_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    (tw, th), _ = cv2.getTextSize(dt_str, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
    cv2.putText(
        image,
        dt_str,
        (w - tw - 15, 28),
        cv2.FONT_HERSHEY_DUPLEX,
        0.6,
        (255, 255, 255),
        1,
    )

    # Sub-text: Active Model | Detections (green)
    sub_text = f"Active Model: {model_name} | Detections: {detection_count}"
    cv2.putText(
        image,
        sub_text,
        (15, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1,
    )


def _hasar_modeli_indir(hedef: Path) -> bool:
    """Hugging Face'ten hasar modelini indirir."""
    try:
        import urllib.request

        print(f"Hasar modeli indiriliyor: {HASAR_MODEL_URL}")
        hedef.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HASAR_MODEL_URL, hedef)
        return hedef.exists()
    except Exception as e:
        print(f"Model indirme başarısız: {e}")
        return False


def hasar_modeli_yükle() -> tuple[Any, str]:
    """
    Önce hasar modelini, bulunamazsa fallback modelini yükler.

    Returns:
        (YOLO model, model_tipi) - "hasar", "car-damage" veya "fallback"
    """
    from ultralytics import YOLO

    proje_root = Path(__file__).parent
    models_dir = proje_root / "models"
    models_dir.mkdir(exist_ok=True)

    # 1. Yerel best.pt (kullanıcının özel hasar modeli)
    best_pt = proje_root / "best.pt"
    if best_pt.exists():
        print("Yerel hasar modeli kullanılıyor: best.pt")
        return YOLO(str(best_pt)), "hasar"

    best_in_models = models_dir / "best.pt"
    if best_in_models.exists():
        print("Yerel hasar modeli kullanılıyor: models/best.pt")
        return YOLO(str(best_in_models)), "hasar"

    # 2. Hugging Face car-damage.pt
    car_damage_pt = models_dir / "car-damage.pt"
    if car_damage_pt.exists():
        print("Hasar modeli kullanılıyor: car-damage.pt")
        return YOLO(str(car_damage_pt)), "car-damage"

    if _hasar_modeli_indir(car_damage_pt):
        print("İndirilen hasar modeli kullanılıyor: car-damage.pt")
        return YOLO(str(car_damage_pt)), "car-damage"

    # 3. Fallback: YOLOv8 nano (genel nesne tespiti)
    print(f"Hasar modeli bulunamadı. Fallback: {FALLBACK_MODEL}")
    return YOLO(FALLBACK_MODEL), "fallback"


def olası_hasar_bolgeleri_tespit_et(
    görüntü_yolu: str,
    çıktı_yolu: str | None = None,
    kontrast_eşik: int = 25,
    minimum_alan: int = 300,
    sadece_bolgeler: bool = False,
) -> list[tuple[int, int, int, int]]:
    """
    Bir fotoğraftaki kontrast farklarından olası hasar bölgelerini tespit eder.

    Args:
        görüntü_yolu: İşlenecek görüntü dosyasının yolu
        çıktı_yolu: Tespit sonuçlarının işaretlendiği görüntüyü kaydetmek için yol
        kontrast_eşik: Canny kenar tespiti için eşik değeri
        minimum_alan: Tespit edilecek minimum bölge alanı
        sadece_bolgeler: True ise çizim yapmadan sadece bölge listesini döner

    Returns:
        (x, y, w, h) koordinatlarını içeren liste
    """
    img = cv2.imread(görüntü_yolu)
    if img is None:
        raise FileNotFoundError(f"Görüntü bulunamadı: {görüntü_yolu}")

    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    kontrast_artırılmış = clahe.apply(gri)
    kenarlar = cv2.Canny(kontrast_artırılmış, kontrast_eşik, int(kontrast_eşik * 2.5))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kenarlar = cv2.dilate(kenarlar, kernel)
    kenarlar = cv2.morphologyEx(kenarlar, cv2.MORPH_CLOSE, kernel)
    konturlar, _ = cv2.findContours(
        kenarlar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    hasar_bolgeleri = []
    img_alan = img.shape[0] * img.shape[1]

    for kontur in konturlar:
        if cv2.contourArea(kontur) < minimum_alan:
            continue
        x, y, w, h = cv2.boundingRect(kontur)
        if w * h > img_alan * 0.8:
            continue
        hasar_bolgeleri.append((x, y, w, h))

    if sadece_bolgeler:
        return hasar_bolgeleri

    sonuç_img = img.copy()
    for x, y, w, h in hasar_bolgeleri:
        cv2.rectangle(sonuç_img, (x, y), (x + w, y + h), RENK_OPENCV, 2)
        cv2.putText(
            sonuç_img,
            "OpenCV",
            (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            RENK_OPENCV,
            1,
        )
    if çıktı_yolu:
        cv2.imwrite(çıktı_yolu, sonuç_img)
        print(f"Sonuç kaydedildi: {çıktı_yolu}")
    return hasar_bolgeleri


def ai_hasar_tespit_et(
    model: Any,
    görüntü_yolu: str,
    güven_eşiği: float = 0.05,
    augment: bool = True,
) -> list[tuple[int, int, int, int, str, float]]:
    """
    YOLO modeli ile hasar/nesne tespiti yapar.

    Returns:
        (x1, y1, x2, y2, sınıf_adı, güven) listesi
    """
    try:
        raw_results = model(görüntü_yolu, verbose=False, augment=augment)
    except Exception as e:
        print(f"[AI Tespit] Model çağrısı başarısız: {e}")
        return []
    if not raw_results:
        print("[AI Tespit] Model hiç sonuç döndürmedi.")
        return []
    results = raw_results[0]
    if results is None:
        print("[AI Tespit] results None döndü.")
        return []
    if results.boxes is None or (hasattr(results.boxes, "__len__") and len(results.boxes) == 0):
        print("[AI Tespit] results.boxes None veya boş - tespit bulunamadı.")
        return []
    tespitler = []
    for box in results.boxes:
        conf = float(box.conf[0])
        if conf < güven_eşiği:
            continue
        cls_id = int(box.cls[0])
        class_name = results.names.get(cls_id, f"class_{cls_id}")
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        tespitler.append((x1, y1, x2, y2, class_name, conf))
    return tespitler


def birleşik_analiz(
    görüntü_yolu: str,
    çıktı_yolu: str,
    kontrast_eşik: int = 25,
    minimum_alan: int = 300,
    güven_eşiği: float = 0.05,
) -> tuple[list, list, str]:
    """
    OpenCV kenar analizi + YOLO AI tespitini birleştirir.
    Sonuçları farklı renklerde tek görselde çizer.

    OpenCV bölgeleri: Kırmızı
    AI tespitleri: Yeşil

    Returns:
        (opencv_bolgeleri, ai_tespitleri, kullanılan_model_tipi)
    """
    img = cv2.imread(görüntü_yolu)
    if img is None:
        raise FileNotFoundError(f"Görüntü bulunamadı: {görüntü_yolu}")

    # OpenCV kenar analizi (çizim yok)
    opencv_bolgeleri = olası_hasar_bolgeleri_tespit_et(
        görüntü_yolu,
        kontrast_eşik=kontrast_eşik,
        minimum_alan=minimum_alan,
        sadece_bolgeler=True,
    )

    # YOLO AI tespiti (fallback: hasar modeli 0 sonuç verirse genel model ile tekrar dene)
    from ultralytics import YOLO

    model, model_tipi = hasar_modeli_yükle()
    ai_tespitleri = ai_hasar_tespit_et(model, görüntü_yolu, güven_eşiği)

    if model_tipi in ("hasar", "car-damage") and len(ai_tespitleri) == 0:
        print("Hasar modeli 0 sonuç döndü. Genel model (yolov8n.pt) ile tekrar deneniyor...")
        fallback_model = YOLO(FALLBACK_MODEL)
        ai_tespitleri = ai_hasar_tespit_et(fallback_model, görüntü_yolu, güven_eşiği)
        model_tipi = "fallback"

    # Birleşik görsel oluştur
    sonuç = img.copy()

    # OpenCV bölgeleri - Kırmızı
    for x, y, w, h in opencv_bolgeleri:
        cv2.rectangle(sonuç, (x, y), (x + w, y + h), RENK_OPENCV, 2)
        cv2.putText(
            sonuç,
            "OpenCV Kenar",
            (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            RENK_OPENCV,
            1,
        )

    # AI tespitleri - Yeşil
    for x1, y1, x2, y2, class_name, conf in ai_tespitleri:
        cv2.rectangle(sonuç, (x1, y1), (x2, y2), RENK_AI, 2)
        etiket = f"AI: {class_name} {conf:.2f}"
        cv2.putText(
            sonuç,
            etiket,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            RENK_AI,
            1,
        )

    # Açıklama (legend) - sol alt köşede
    h, w = sonuç.shape[:2]
    cv2.rectangle(sonuç, (5, h - 65), (250, h - 5), (255, 255, 255), -1)
    cv2.putText(sonuç, "Red: OpenCV edge", (10, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RENK_OPENCV, 1)
    cv2.putText(sonuç, "Green: AI (YOLO)", (10, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RENK_AI, 1)

    # Industrial HUD overlay (üst banner)
    model_display = "car-damage" if model_tipi in ("hasar", "car-damage") else "yolov8n"
    total_detections = len(opencv_bolgeleri) + len(ai_tespitleri)
    draw_hud(sonuç, model_display, total_detections)

    cv2.imwrite(çıktı_yolu, sonuç)
    print(f"Birleşik sonuç kaydedildi: {çıktı_yolu}")
    return opencv_bolgeleri, ai_tespitleri, model_tipi


def main():
    """Örnek kullanım - birleşik analiz."""
    data_dir = Path(__file__).parent / "data"
    resimler = list(data_dir.glob("*.jpg")) + list(data_dir.glob("*.png"))

    if not resimler:
        print("Kullanım: data/ klasörüne hasar tespiti yapılacak görüntüleri ekleyin.")
        return

    görüntü = resimler[0]
    çıktı = data_dir / f"birleşik_sonuç_{görüntü.name}"

    opencv_bolgeleri, ai_tespitleri, model_tipi = birleşik_analiz(
        str(görüntü),
        str(çıktı),
        güven_eşiği=0.05,
    )

    model_etiket = "hasar (car-damage/best.pt)" if model_tipi in ("hasar", "car-damage") else "genel (yolov8n.pt)"
    print("-" * 50)
    print(f"ANALİZ SONUCU: {görüntü.name}")
    print("-" * 50)
    print(f"  OpenCV bölgeleri: {len(opencv_bolgeleri)} adet")
    print(f"  AI tespitleri: {len(ai_tespitleri)} adet")
    print(f"  Kullanılan model: {model_etiket}")
    print("-" * 50)
    for x1, y1, x2, y2, cls, conf in ai_tespitleri:
        print(f"    - {cls}: {conf:.2f}")


if __name__ == "__main__":
    main()

import os
import json
import numpy as np
import cv2
import tensorflow as tf
from mtcnn import MTCNN
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from tensorflow.keras.applications.xception import preprocess_input
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# AYARLAR
# ==========================================
TEST_VIDEO_KLASORU = "C:/Users/Gaming/Desktop/dfdc_train_part_3/" 
METADATA_JSON_YOLU = "C:/Users/Gaming/Desktop/dfdc_train_part_3/metadata.json"

VIDEO_MODEL_PATH = 'video_model.h5'

# Hedeflenen Video Sayıları
HEDEF_GERCEK_SAYISI = 100
HEDEF_SAHTE_SAYISI = 200
# ==========================================

def init_system():
    print("\n--- ÖZEL SEÇİMLİ TEST SİSTEMİ BAŞLATILIYOR ---")
    try:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

        print("1. Video Modeli yükleniyor...")
        video_model = tf.keras.models.load_model(VIDEO_MODEL_PATH)
        
        print("2. Yüz Dedektörü hazırlanıyor...")
        detector = MTCNN()
        
        return video_model, detector
    except Exception as e:
        print(f"❌ HATA: {e}")
        exit()

def videoyu_analiz_et(video_path, v_model, detector):
    video_skorlari = []
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames > 10:
        # Hız için 5 farklı kareye bak
        kareler = np.linspace(0, total_frames-5, 5, dtype=int)
        
        for k in kareler:
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ret, frame = cap.read()
            if not ret: continue
            
            try:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                yuzler = detector.detect_faces(frame_rgb)
                
                if yuzler:
                    yuz = max(yuzler, key=lambda b: b['box'][2] * b['box'][3])
                    x, y, w, h = yuz['box']
                    x, y = abs(x), abs(y)
                    
                    yuz_img = frame_rgb[y:y+h, x:x+w]
                    yuz_img = cv2.resize(yuz_img, (256, 256))
                    
                    yuz_batch = preprocess_input(np.expand_dims(yuz_img, axis=0))
                    pred = v_model.predict(yuz_batch, verbose=0)[0][0]
                    video_skorlari.append(pred)
            except: pass
    cap.release()
    
    if not video_skorlari:
        return None
        
    return np.mean(video_skorlari)

def main():
    v_model, detector = init_system()
    
    if not os.path.exists(METADATA_JSON_YOLU):
        print("❌ Metadata bulunamadı!")
        return

    print("📂 Metadata taranıyor...")
    with open(METADATA_JSON_YOLU, 'r') as f:
        metadata = json.load(f)
    
    tum_dosyalar = [f for f in os.listdir(TEST_VIDEO_KLASORU) if f.lower().endswith(('.mp4', '.avi', '.mov'))]
    
    # --- VİDEO SEÇİM MANTIĞI ---
    secilen_videolar = []
    sayac_gercek = 0
    sayac_sahte = 0
    
    print(f"🎯 Hedef: {HEDEF_GERCEK_SAYISI} Gerçek / {HEDEF_SAHTE_SAYISI} Sahte video seçiliyor...")
    
    for dosya in tum_dosyalar:
        # Hedeflere ulaşıldıysa döngüyü kır
        if sayac_gercek >= HEDEF_GERCEK_SAYISI and sayac_sahte >= HEDEF_SAHTE_SAYISI:
            break
            
        if dosya not in metadata: continue
        
        etiket = metadata[dosya]['label'] # "REAL" veya "FAKE"
        
        if etiket == 'REAL' and sayac_gercek < HEDEF_GERCEK_SAYISI:
            secilen_videolar.append(dosya)
            sayac_gercek += 1
        elif etiket == 'FAKE' and sayac_sahte < HEDEF_SAHTE_SAYISI:
            secilen_videolar.append(dosya)
            sayac_sahte += 1
            
    print(f"✅ Seçim Tamamlandı: {sayac_gercek} Gerçek, {sayac_sahte} Sahte. Toplam: {len(secilen_videolar)}")
    
    if len(secilen_videolar) == 0:
        print("❌ Hiç video seçilemedi! Klasörü veya metadata'yı kontrol et.")
        return

    # --- TEST AŞAMASI ---
    y_true = []
    y_pred = []
    
    print("\n🚀 Analiz Başlıyor...")
    for video_adi in tqdm(secilen_videolar):
        durum = metadata[video_adi]['label']
        gercek_deger = 1 if durum == "FAKE" else 0 # 1: Fake, 0: Real
        
        tam_yol = os.path.join(TEST_VIDEO_KLASORU, video_adi)
        skor = videoyu_analiz_et(tam_yol, v_model, detector)
        
        if skor is None:
            tahmin_deger = 1 # Yüz bulamazsa risk alma, Fake de.
        else:
            tahmin_deger = 1 if skor > 0.5 else 0
        
        y_true.append(gercek_deger)
        y_pred.append(tahmin_deger)

    # --- HESAPLAMALAR ---
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    # --- RAPORLAMA ---
    print("\n" + "="*50)
    print("📊 GELİŞMİŞ TEST RAPORU")
    print("="*50)
    
    print(f"Test Edilen: {len(y_true)} Video ({sayac_gercek} Real / {sayac_sahte} Fake)")
    print("-" * 30)
    print(f"✅ Doğruluk (Accuracy) : %{acc*100:.2f}")
    print(f"🎯 Kesinlik (Precision): %{prec*100:.2f}")
    print(f"🔎 Duyarlılık (Recall) : %{rec*100:.2f}")
    print(f"⚖️ F1 Skoru            : %{f1*100:.2f}")
    print("-" * 30)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\n📈 Confusion Matrix:")
    print(cm)
    
    # Görsel Çizim
    try:
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['REAL', 'FAKE'], 
                    yticklabels=['REAL', 'FAKE'])
        plt.xlabel('Tahmin Edilen')
        plt.ylabel('Gerçek Durum')
        plt.title(f'Confusion Matrix\nF1 Score: %{f1*100:.2f} | Accuracy: %{acc*100:.2f}')
        
        plt.savefig('test_sonucu_ozel.png')
        print(f"\n🖼️  Grafik kaydedildi: test_sonucu_ozel.png")
    except Exception as e:
        print(f"Grafik hatası: {e}")

if __name__ == '__main__':
    main()
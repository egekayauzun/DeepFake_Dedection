from flask import Flask, render_template, jsonify, request
import os
import time
import random
from moviepy.editor import VideoFileClip
import numpy as np
import base64

# Gerekli AI ve İşleme Kütüphaneleri
import tensorflow as tf
import cv2
from mtcnn.mtcnn import MTCNN
import librosa

# Xception Gözlüğü
from tensorflow.keras.applications.xception import preprocess_input 

app = Flask(__name__)
UPLOADS_DIR = 'uploads'
os.makedirs(UPLOADS_DIR, exist_ok=True)

# -----------------------------------------------------------------
# 1. MODELLERİ YÜKLEME
# -----------------------------------------------------------------
video_model = None
audio_model = None
detector = None

print("\n--- SİSTEM BAŞLATILIYOR ---")
try:
    print("1. Video Modeli yükleniyor...")
    video_model = tf.keras.models.load_model('video_model.h5')
    print("   -> Video Modeli Hazır.")
    
    print("2. Ses Modeli (ASVspoof) yükleniyor...")
    audio_model = tf.keras.models.load_model('asvspoof_model.h5')
    print("   -> Ses Modeli Hazır.")
    
    print("3. Yüz Dedektörü yükleniyor...")
    detector = MTCNN()
    print("   -> Dedektör Hazır.")
    
except Exception as e:
    print(f"\n!!! HATA: Modeller yüklenemedi: {e}")

def resim_base64_yap(img_array):
    _, buffer = cv2.imencode('.jpg', img_array)
    return base64.b64encode(buffer).decode('utf-8')

# -----------------------------------------------------------------
# 2. VİDEO VE SES FONKSİYONLARI (Aynı Kalıyor)
# -----------------------------------------------------------------
def feature_extract_asvspoof(audio_path):
    try:
        SR = 16000
        DURATION = 4
        MAX_LEN = 173
        y, sr = librosa.load(audio_path, sr=SR, duration=DURATION)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        mfcc_combined = np.concatenate([mfcc, mfcc_delta, mfcc_delta2], axis=0)
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        combined = np.concatenate([mfcc_combined, mel_db], axis=0)
        
        if combined.shape[1] < MAX_LEN:
            pad = MAX_LEN - combined.shape[1]
            combined = np.pad(combined, ((0, 0), (0, pad)), mode='constant')
        else:
            combined = combined[:, :MAX_LEN]
        return combined.reshape(1, combined.shape[0], combined.shape[1], 1)
    except Exception as e:
        return None

def gercek_ses_tahmini_et(audio_yolu):
    if not audio_model: return None
    try:
        processed_data = feature_extract_asvspoof(audio_yolu)
        if processed_data is not None:
            return audio_model.predict(processed_data, verbose=0)[0][0]
        return None
    except: return None

def gercek_video_tahmini_et(video_yolu):
    if not video_model or not detector: return None, []
    cap = cv2.VideoCapture(video_yolu)
    tahminler = [] 
    ornek_yuzler = [] 
    frame_sayaci = 0
    FRAME_ATLAMA = 10 

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        if frame_sayaci % FRAME_ATLAMA == 0:
            try:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                sonuclar = detector.detect_faces(frame_rgb)
                if sonuclar:
                    yuz_bilgisi = max(sonuclar, key=lambda b: b['box'][2] * b['box'][3])
                    (x, y, w, h) = yuz_bilgisi['box']
                    x, y = abs(x), abs(y)
                    yuz_rgb = frame_rgb[y:y+h, x:x+w]
                    
                    if len(ornek_yuzler) < 6:
                        yuz_bgr = cv2.cvtColor(yuz_rgb, cv2.COLOR_RGB2BGR)
                        ornek_yuzler.append(resim_base64_yap(yuz_bgr))

                    yuz_model = cv2.resize(yuz_rgb, (256, 256))
                    yuz_batch = np.expand_dims(yuz_model, axis=0) 
                    yuz_final = preprocess_input(yuz_batch) 
                    tahminler.append(video_model.predict(yuz_final, verbose=0)[0][0])
            except: pass
        frame_sayaci += 1
    cap.release()
    if not tahminler: return None, []
    return np.mean(tahminler), ornek_yuzler

# -----------------------------------------------------------------
# 3. API YOLLARI (GÜNCELLENDİ)
# -----------------------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/detect', methods=['POST'])
def detect_api():
    if 'video' not in request.files: return jsonify({"hata": "Dosya yok"}), 400
    
    file = request.files['video']
    # Frontend'den gelen 'mod' bilgisini al (video, audio, both)
    analiz_modu = request.form.get('analiz_modu', 'both') 
    
    if file:
        filename = file.filename
        dosya_yolu = os.path.join(UPLOADS_DIR, filename)
        file.save(dosya_yolu)
        
        video_skoru = None
        ses_skoru = None
        yuzler = []
        final_skor = 0
        
        try:
            # 1. Video Analizi (Eğer seçildiyse)
            if analiz_modu in ['video', 'both']:
                video_skoru, yuzler = gercek_video_tahmini_et(dosya_yolu)
            
            # 2. Ses Analizi (Eğer seçildiyse)
            if analiz_modu in ['audio', 'both']:
                # Dosyadan sesi ayır
                temp_audio = os.path.splitext(dosya_yolu)[0] + ".wav"
                try:
                    vc = VideoFileClip(dosya_yolu)
                    if vc.audio is not None:
                        vc.audio.write_audiofile(temp_audio, codec='pcm_s16le', verbose=False, logger=None)
                        vc.close()
                        ses_skoru = gercek_ses_tahmini_et(temp_audio)
                    else:
                        vc.close()
                    
                    if os.path.exists(temp_audio): os.remove(temp_audio)
                except:
                    # VideoFileClip başarısız olursa (örn. saf ses dosyası yüklendiyse)
                    ses_skoru = gercek_ses_tahmini_et(dosya_yolu)

            # 3. HESAPLAMA MANTIĞI (İstediğin Kurallar)
            kullanilan_yontem = ""
            
            # DURUM A: Sadece Görüntü Seçildi
            if analiz_modu == 'video':
                if video_skoru is not None:
                    final_skor = video_skoru
                    kullanilan_yontem = "Sadece Görüntü (%100)"
                else:
                    return jsonify({"hata": "Videoda yüz bulunamadı."}), 400

            # DURUM B: Sadece Ses Seçildi
            elif analiz_modu == 'audio':
                if ses_skoru is not None:
                    final_skor = ses_skoru
                    kullanilan_yontem = "Sadece Ses (%100)"
                else:
                    return jsonify({"hata": "Ses verisi algılanamadı."}), 400

            # DURUM C: Ses ve Görüntü (Her İkisi)
            elif analiz_modu == 'both':
                if video_skoru is not None and ses_skoru is not None:
                    # KRİTİK KISIM: %90 Görüntü + %10 Ses
                    final_skor = (video_skoru * 0.90) + (ses_skoru * 0.10)
                    kullanilan_yontem = "Hibrit (%90 Görüntü + %10 Ses)"
                elif video_skoru is not None:
                    final_skor = video_skoru # Ses yoksa mecburen sadece video
                    kullanilan_yontem = "Sadece Görüntü (Ses bulunamadı)"
                elif ses_skoru is not None:
                    final_skor = ses_skoru
                    kullanilan_yontem = "Sadece Ses (Yüz bulunamadı)"
                else:
                     return jsonify({"hata": "Veri çıkarılamadı."}), 400

            # Sonuç Metni
            ESIK = 0.50
            sonuc_metni = "Deepfake" if final_skor > ESIK else "Gerçek"

            return jsonify({
                "sonuc": sonuc_metni,
                "final_skor": f"{final_skor:.2f}",
                "video_skoru": f"{video_skoru:.2f}" if video_skoru is not None else "-",
                "ses_skoru": f"{ses_skoru:.2f}" if ses_skoru is not None else "-",
                "yuzler": yuzler,
                "kullanilan_yontem": kullanilan_yontem,
                "analiz_modu": analiz_modu
            })

        except Exception as e:
            return jsonify({"hata": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True) 
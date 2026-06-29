import cv2
from mtcnn.mtcnn import MTCNN
import os
import random
import glob
from tqdm import tqdm

# --- AYARLAR ---
GERCEK_VIDEO_YOLU = "DENEME_VERI_SETI/deneme_gercek/"
SAHTE_VIDEO_YOLU = "DENEME_VERI_SETI/deneme_sahte/"
KAYIT_ANA_DIZINI = "veri_seti_yuzler/"

EGITIM_ORANI = 0.8 
FRAME_ATLAMA = 15 
BOYUT = (256, 256)
# --- AYARLAR BİTTİ ---

try:
    detector = MTCNN()
except Exception as e:
    print(f"HATA: MTCNN yüklenemedi: {e}")
    exit()

# Klasörleri oluştur
for yol in [os.path.join(KAYIT_ANA_DIZINI, "egitim", "gercek"),
            os.path.join(KAYIT_ANA_DIZINI, "egitim", "sahte"),
            os.path.join(KAYIT_ANA_DIZINI, "dogrulama", "gercek"),
            os.path.join(KAYIT_ANA_DIZINI, "dogrulama", "sahte")]:
    os.makedirs(yol, exist_ok=True)

# --- YENİ FONKSİYON: Zaten işlenmiş mi kontrol et ---
def video_zaten_islenmis_mi(video_adi, kayit_dizini):
    # Video adının uzantısız hali (örn: 'video1')
    video_kok_adi = os.path.splitext(video_adi)[0]
    # Klasörde 'video1_frame*.jpg' formatında dosya var mı?
    arama_deseni = os.path.join(kayit_dizini, f"{video_kok_adi}_frame*.jpg")
    bulunanlar = glob.glob(arama_deseni)
    
    if len(bulunanlar) > 0:
        return True # Evet, bu videodan en az 1 kare kaydedilmiş
    return False
# -----------------------------------------------------

def yuzleri_isle_ve_kaydet(video_listesi, kaynak_klasor, etiket):
    print(f"--- '{etiket}' etiketli videolar kontrol ediliyor ---")
    
    # Not: Yeni video eklendiğinde shuffle sırası değişebilir, 
    # bu yüzden eğitim/doğrulama ayrımı videolara göre sabitlenmelidir.
    # Şimdilik basitlik adına sort() ile sabitliyoruz.
    video_listesi.sort() 
    
    ayirma_noktasi = int(len(video_listesi) * EGITIM_ORANI)
    video_setleri = {
        "egitim": video_listesi[:ayirma_noktasi],
        "dogrulama": video_listesi[ayirma_noktasi:]
    }

    yeni_islenen_sayisi = 0
    atlanan_sayisi = 0

    for set_adi, videolar in video_setleri.items():
        kayit_dizini = os.path.join(KAYIT_ANA_DIZINI, set_adi, etiket)
        
        for video_adi in tqdm(videolar, desc=f"[{set_adi}]"):
            
            # --- KONTROL MEKANİZMASI ---
            if video_zaten_islenmis_mi(video_adi, kayit_dizini):
                atlanan_sayisi += 1
                continue # Bu videoyu pas geç, sıradakine git
            # ---------------------------

            video_yolu = os.path.join(kaynak_klasor, video_adi)
            cap = cv2.VideoCapture(video_yolu)
            frame_sayaci = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                
                if frame_sayaci % FRAME_ATLAMA == 0:
                    try:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        sonuclar = detector.detect_faces(frame_rgb)
                        
                        if sonuclar:
                            (x, y, w, h) = sonuclar[0]['box']
                            x, y = abs(x), abs(y)
                            yuz = frame[y:y+h, x:x+w]
                            yuz = cv2.resize(yuz, BOYUT)
                            
                            yeni_ad = f"{os.path.splitext(video_adi)[0]}_frame{frame_sayaci}.jpg"
                            cv2.imwrite(os.path.join(kayit_dizini, yeni_ad), yuz)
                            yeni_islenen_sayisi += 1
                    except: pass
                frame_sayaci += 1
            cap.release()
            
    print(f"  -> {yeni_islenen_sayisi} yeni yüz kaydedildi.")
    print(f"  -> {atlanan_sayisi} video zaten var olduğu için atlandı.")

# --- BAŞLAT ---
print("İşlem Başlıyor... (Var olanlar atlanacak)")

# 1. Gerçek Videolar
try:
    l_gercek = os.listdir(GERCEK_VIDEO_YOLU)
    yuzleri_isle_ve_kaydet(l_gercek, GERCEK_VIDEO_YOLU, "gercek")
except Exception as e: print(f"Hata (Gerçek): {e}")

# 2. Sahte Videolar
try:
    l_sahte = os.listdir(SAHTE_VIDEO_YOLU)
    yuzleri_isle_ve_kaydet(l_sahte, SAHTE_VIDEO_YOLU, "sahte")
except Exception as e: print(f"Hata (Sahte): {e}")

print("\nTAMAMLANDI.")
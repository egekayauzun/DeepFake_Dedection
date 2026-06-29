import json
import os
import shutil
import random
from tqdm import tqdm

# --- AYARLAR ---
# Klasör yollarını kontrol et
KAYNAK_KLASOR = "C:/Users/Gaming/Desktop/celeb-data/" 
JSON_DOSYASI = "C:/Users/Gaming/Desktop/dfdc_train_part_3/metadata.json"
HEDEF_ANA_KLASOR = "DENEME_VERI_SETI/"
# -----------------

# Hedef klasörleri oluştur
hedef_gercek = os.path.join(HEDEF_ANA_KLASOR, "deneme_gercek")
hedef_sahte = os.path.join(HEDEF_ANA_KLASOR, "deneme_sahte")
os.makedirs(hedef_gercek, exist_ok=True)
os.makedirs(hedef_sahte, exist_ok=True)

print("Metadata taranıyor...")
with open(JSON_DOSYASI, 'r') as f:
    data = json.load(f)

# --- 1. ADIM: ÖNCE LİSTELERİ OLUŞTUR ---
list_gercek = []
list_sahte = []

print("Videolar sınıflandırılıyor...")
for video_adi, bilgiler in tqdm(data.items()):
    kaynak_yolu = os.path.join(KAYNAK_KLASOR, video_adi)
    
    # Dosya fiziksel olarak var mı?
    if os.path.exists(kaynak_yolu):
        etiket = bilgiler.get('label')
        if etiket == "REAL":
            list_gercek.append(video_adi)
        elif etiket == "FAKE":
            list_sahte.append(video_adi)

# --- 2. ADIM: LİMİTİ BELİRLE (AZ OLAN KAZANIR) ---
# Hangi taraf daha azsa, limit o sayı olur. Böylece eşitlik bozulmaz.
limit = min(len(list_gercek), len(list_sahte))

print(f"\n--- ANALİZ SONUCU ---")
print(f"Kaynakta Bulunan Gerçek: {len(list_gercek)}")
print(f"Kaynakta Bulunan Sahte : {len(list_sahte)}")
print(f"-> BELİRLENEN LİMİT  : {limit} (Her iki taraftan da bu kadar alınacak)")

# Listeleri karıştır (Hep aynılarını almamak için)
random.shuffle(list_gercek)
random.shuffle(list_sahte)

# Limit kadarını kesip al
secilen_gercekler = list_gercek[:limit]
secilen_sahteler = list_sahte[:limit]

# --- 3. ADIM: GÜVENLİ KOPYALAMA ---
def kopyala(liste, hedef_klasor, etiket):
    sayac = 0
    for video_adi in tqdm(liste, desc=f"{etiket} Kopyalanıyor"):
        kaynak = os.path.join(KAYNAK_KLASOR, video_adi)
        hedef = os.path.join(hedef_klasor, video_adi)
        
        # Zaten varsa kopyalama (Zaman kaybı olmasın)
        if not os.path.exists(hedef):
            try:
                shutil.copy(kaynak, hedef)
                sayac += 1
            except Exception as e:
                print(f"Hata: {e}")
    return sayac

# Kopyalamayı başlat
c_gercek = kopyala(secilen_gercekler, hedef_gercek, "GERÇEK")
c_sahte = kopyala(secilen_sahteler, hedef_sahte, "SAHTE")

print(f"\n--- İŞLEM TAMAMLANDI ---")
print(f"Kopyalanan Gerçek: {c_gercek}")
print(f"Kopyalanan Sahte : {c_sahte}")
print(f"Klasördeki Toplam Durum: {len(os.listdir(hedef_gercek))} Gerçek / {len(os.listdir(hedef_sahte))} Sahte")
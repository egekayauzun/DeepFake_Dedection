import os
import shutil
import random
from tqdm import tqdm

# --- AYARLAR (Sessiz Videoların Olduğu Klasörler) ---
KAYNAK_GERCEK = "C:/Users/Gaming/Desktop/celeb-data/celeb-real/" 
KAYNAK_SAHTE  = "C:/Users/Gaming/Desktop/celeb-data/Celeb-synthesis/"

# Hedef (Projenin İçi - Dokunmayın)
HEDEF_ANA_KLASOR = "DENEME_VERI_SETI/"
# ----------------------------------------------------

hedef_gercek_dir = os.path.join(HEDEF_ANA_KLASOR, "deneme_gercek")
hedef_sahte_dir = os.path.join(HEDEF_ANA_KLASOR, "deneme_sahte")

# Klasörler yoksa oluştur (Varsa hata vermez)
os.makedirs(hedef_gercek_dir, exist_ok=True)
os.makedirs(hedef_sahte_dir, exist_ok=True)

# 1. Dosyaları Listele
def video_listesi_al(klasor):
    if not os.path.exists(klasor):
        print(f"HATA: Klasör bulunamadı -> {klasor}")
        return []
    return [f for f in os.listdir(klasor) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]

print("Kaynaklar taranıyor...")
list_gercek = video_listesi_al(KAYNAK_GERCEK)
list_sahte = video_listesi_al(KAYNAK_SAHTE)

print(f"Bulunan Sessiz Gerçek Video: {len(list_gercek)}")
print(f"Bulunan Sessiz Sahte Video : {len(list_sahte)}")

if len(list_gercek) == 0 or len(list_sahte) == 0:
    print("HATA: Kaynak klasörlerin birinde video yok. Yolları kontrol et.")
    exit()

# 2. Dengeleme (Limit Belirleme)
limit = min(len(list_gercek), len(list_sahte))
print(f"-> EŞİTLİK İÇİN LİMİT: {limit} (Her iki taraftan bu kadar eklenecek)")

# 3. Rastgele Karıştır ve Seç
random.shuffle(list_gercek)
random.shuffle(list_sahte)

secilen_gercekler = list_gercek[:limit]
secilen_sahteler = list_sahte[:limit]

# 4. Kopyalama Fonksiyonu
def kopyala(dosya_listesi, kaynak_klasor, hedef_klasor, etiket):
    sayac = 0
    atlanan = 0
    
    for dosya_adi in tqdm(dosya_listesi, desc=f"{etiket} Ekleniyor"):
        kaynak_yolu = os.path.join(kaynak_klasor, dosya_adi)
        
        # Çakışmayı önlemek için isme 'sessiz_' ekle
        yeni_isim = "sessiz_" + dosya_adi
        hedef_yolu = os.path.join(hedef_klasor, yeni_isim)
        
        # --- KONTROL: Zaten var mı? ---
        if os.path.exists(hedef_yolu):
            atlanan += 1
            continue
        # ------------------------------
            
        try:
            shutil.copy(kaynak_yolu, hedef_yolu)
            sayac += 1
        except Exception as e:
            print(f"Hata: {e}")
            
    return sayac, atlanan

# İşlemi Başlat
print("\n--- EKLEME BAŞLIYOR (Eskiler Silinmeyecek) ---")
g_eklenen, g_atlanan = kopyala(secilen_gercekler, KAYNAK_GERCEK, hedef_gercek_dir, "GERÇEK")
s_eklenen, s_atlanan = kopyala(secilen_sahteler, KAYNAK_SAHTE, hedef_sahte_dir, "SAHTE")

print("\n--- SONUÇ ---")
print(f"Eklenen Gerçek: {g_eklenen} (Zaten var olduğu için atlanan: {g_atlanan})")
print(f"Eklenen Sahte : {s_eklenen} (Zaten var olduğu için atlanan: {s_atlanan})")

toplam_g = len(os.listdir(hedef_gercek_dir))
toplam_s = len(os.listdir(hedef_sahte_dir))
print(f"\nŞU ANKI TOPLAM DEPO: {toplam_g} Gerçek / {toplam_s} Sahte")
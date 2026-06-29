# DeepFake Detection

Video ve ses tabanli deepfake tespit sistemi. Flask web arayuzu uzerinden video yukleyerek goruntu, ses veya hibrit analiz yapabilirsiniz.

## Ozellikler

- **Video analizi:** Xception tabanli yuz tespiti ve siniflandirma
- **Ses analizi:** ASVspoof tabanli ses deepfake tespiti
- **Hibrit mod:** %90 goruntu + %10 ses agirlikli birlestirme
- **Web arayuzu:** Flask ile dosya yukleme ve sonuc gosterimi

## Kurulum

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Tarayicida `http://127.0.0.1:5000` adresine gidin.

## Proje Yapisi

| Dosya | Aciklama |
|-------|----------|
| `app.py` | Flask API ve tahmin mantigi |
| `egitim_video.py` | Video modeli egitimi |
| `egitim_ses.py` | Ses modeli egitimi |
| `test_performansi.py` | Model performans testi |
| `video_model.h5` | Egitilmis video modeli |
| `asvspoof_model.h5` | Egitilmis ses modeli |

## Notlar

- Egitim veri setleri (`DENEME_VERI_SETI`, `veri_seti_*`) boyut nedeniyle repoda yer almaz.
- Yuklenen dosyalar `uploads/` klasorune kaydedilir.

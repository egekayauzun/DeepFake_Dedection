import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input # <-- Sihirli Gözlük
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import os

# --- AYARLAR (YEREL BİLGİSAYAR İÇİN) ---
VERI_SETI_YOLU = "veri_seti_yuzler/" # Proje klasörünün içindeki yol
EGITIM_DIZINI = os.path.join(VERI_SETI_YOLU, "egitim")
DOGRULAMA_DIZINI = os.path.join(VERI_SETI_YOLU, "dogrulama")

BOYUT = (256, 256) 
BATCH_SIZE = 32 # Ryzen işlemcin için ideal
EPOCHS = 10     # Transfer learning hızlıdır, 10 tur yeterli olur
KAYIT_ADI = "video_model.h5"
# --- AYARLAR BİTTİ ---

print("GPU Durumu:", tf.config.list_physical_devices('GPU'))

# --- MODEL YÜKLEME / KURMA ---
model = None

# 1. Eğer daha önce eğitilmiş bir model varsa onu yükle (Kaldığı yerden devam et)
if os.path.exists(KAYIT_ADI):
    print(f"\n!!! DİKKAT: '{KAYIT_ADI}' bulundu. Mevcut model yükleniyor...")
    try:
        model = load_model(KAYIT_ADI)
        print("-> Eski model başarıyla yüklendi. Eğitim bunun üzerine devam edecek.")
    except Exception as e:
        print(f"-> Dosya bozuk veya uyumsuz. Sıfırdan başlanacak. Hata: {e}")
        model = None

# 2. Yoksa sıfırdan kur (Transfer Learning Modu)
if model is None:
    print("\n-> Sıfırdan XceptionNet kuruluyor (Transfer Learning)...")
    base_model = Xception(weights='imagenet', include_top=False, input_shape=(BOYUT[0], BOYUT[1], 3))
    
    # Modeli Dondur (CPU için en hızlı ve stabil yöntem)
    base_model.trainable = False 

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    # Modeli Derle (run_eagerly=True ile Numpy hatası engellendi)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'],
                  run_eagerly=True)

model.summary()

# --- VERİ YÜKLEYİCİLER ---
# preprocess_input kullanımı ŞARTTIR (Xception için -1 ile 1 arası normalizasyon)
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input, 
    rotation_range=30,      
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest')

validation_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input)

try:
    train_generator = train_datagen.flow_from_directory(
            EGITIM_DIZINI,
            target_size=BOYUT,
            batch_size=BATCH_SIZE,
            class_mode='binary')

    validation_generator = validation_datagen.flow_from_directory(
            DOGRULAMA_DIZINI,
            target_size=BOYUT,
            batch_size=BATCH_SIZE,
            class_mode='binary',
            shuffle=False)
except FileNotFoundError:
    print(f"HATA: '{VERI_SETI_YOLU}' klasörü bulunamadı. Lütfen önce 'py veri_on_isleme.py' çalıştırın.")
    exit()

# --- EĞİTİMİ BAŞLAT ---
checkpoint = ModelCheckpoint(KAYIT_ADI, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)
early_stop = EarlyStopping(monitor='val_loss', patience=3, verbose=1)

print("Eğitim Başlıyor...")

# steps_per_epoch parametresi kaldırıldı (Otomatik hesaplama)
history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        callbacks=[checkpoint, early_stop] 
)

print(f"\n--- EĞİTİM TAMAMLANDI ---")
print(f"Model '{KAYIT_ADI}' dosyasına kaydedildi.")
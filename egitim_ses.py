import numpy as np
import librosa
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import os
import pandas as pd
from pathlib import Path
import warnings
import json
from datetime import datetime
warnings.filterwarnings('ignore')

print("=" * 80)
print("SAHTE SES TESPİT SİSTEMİ - GELİŞMİŞ & DENGELİ EĞİTİM v3.0")
print("=" * 80)

# =============================================================================
# KONFIGURASYON
# =============================================================================
class Config:
    # Veri ayarları - DENGELI
    MAX_SAMPLES_TRAIN = 20000  # Daha fazla veri
    MAX_SAMPLES_DEV = 4000
    
    # DENGE KONTROLÜ - ÖNEMLİ!
    BALANCE_CLASSES = True  # Sınıfları dengele
    
    # Ses işleme
    SAMPLE_RATE = 16000
    DURATION = 4
    N_MFCC = 40
    N_MELS = 128
    
    # Model - Daha konservatif
    EPOCHS = 30
    BATCH_SIZE = 32  # Daha küçük batch = daha iyi generalization
    LEARNING_RATE = 0.0001  # Daha yavaş öğrenme
    
    # Veri artırma - AZALTILDI
    USE_AUGMENTATION = True
    AUGMENTATION_FACTOR = 1  # Sadece 1 augmentation (toplam 2x)
    
    # Regularization - ARTIRILDI
    DROPOUT_RATE = 0.5  # Daha yüksek dropout
    L2_RATE = 0.01  # Daha güçlü L2
    
    MODEL_TYPE = "CNN_REGULARIZED"
    SAVE_DIR = "models"
    LOG_DIR = "logs"

config = Config()
os.makedirs(config.SAVE_DIR, exist_ok=True)
os.makedirs(config.LOG_DIR, exist_ok=True)

print(f"\n📋 Yeni Konfigürasyon (Overfitting Önleme):")
print(f"   • Eğitim Örnekleri: {config.MAX_SAMPLES_TRAIN}")
print(f"   • Sınıf Dengeleme: {config.BALANCE_CLASSES}")
print(f"   • Dropout Rate: {config.DROPOUT_RATE}")
print(f"   • L2 Regularization: {config.L2_RATE}")
print(f"   • Learning Rate: {config.LEARNING_RATE}")
print(f"   • Batch Size: {config.BATCH_SIZE}")

# =============================================================================
# VERİ YOLLARI
# =============================================================================
print("\n[1/7] Veri seti yolları bulunuyor...")

def find_file(filename, search_path):
    for root, dirs, files in os.walk(search_path):
        if filename in files:
            return os.path.join(root, filename)
    return None

def find_dir(dirname, search_path):
    for root, dirs, files in os.walk(search_path):
        if dirname in dirs:
            return os.path.join(root, dirname)
    return None

TRAIN_PROTOCOL = find_file("ASVspoof2019.LA.cm.train.trn.txt", "data")
DEV_PROTOCOL = find_file("ASVspoof2019.LA.cm.dev.trl.txt", "data")

if TRAIN_PROTOCOL:
    train_base = find_dir("ASVspoof2019_LA_train", "data")
    TRAIN_DIR = os.path.join(train_base, "flac") if train_base else None
else:
    TRAIN_DIR = None

if DEV_PROTOCOL:
    dev_base = find_dir("ASVspoof2019_LA_dev", "data")
    DEV_DIR = os.path.join(dev_base, "flac") if dev_base else None
else:
    DEV_DIR = None

if not TRAIN_PROTOCOL or not TRAIN_DIR:
    print("❌ HATA: Veri seti bulunamadı!")
    exit()

if not DEV_PROTOCOL:
    DEV_PROTOCOL = TRAIN_PROTOCOL
if not DEV_DIR:
    DEV_DIR = TRAIN_DIR

print(f"✓ Train: {TRAIN_DIR}")
print(f"✓ Dev: {DEV_DIR}")

# =============================================================================
# PROTOCOL OKU
# =============================================================================
print("\n[2/7] Protocol dosyaları okunuyor...")

def load_protocol(protocol_file):
    data = []
    with open(protocol_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                data.append({
                    'file_name': parts[1],
                    'label': 0 if parts[4] == 'bonafide' else 1
                })
    return pd.DataFrame(data)

train_protocol = load_protocol(TRAIN_PROTOCOL)
dev_protocol = load_protocol(DEV_PROTOCOL)

print(f"✓ Train: {len(train_protocol)} (Gerçek: {(train_protocol['label']==0).sum()}, Sahte: {(train_protocol['label']==1).sum()})")
print(f"✓ Dev: {len(dev_protocol)} (Gerçek: {(dev_protocol['label']==0).sum()}, Sahte: {(dev_protocol['label']==1).sum()})")

# =============================================================================
# SES İŞLEME - BASİTLEŞTİRİLMİŞ
# =============================================================================
print("\n[3/7] Ses işleme hazırlanıyor...")

class AudioFeatureExtractor:
    def __init__(self, sr=16000, duration=4, n_mfcc=40, n_mels=128):
        self.sr = sr
        self.duration = duration
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels
        self.max_len = 173
        
    def extract_mfcc(self, audio):
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=self.n_mfcc)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        return np.concatenate([mfcc, mfcc_delta, mfcc_delta2], axis=0)
    
    def extract_mel_spectrogram(self, audio):
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=self.sr, n_mels=self.n_mels)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def normalize_length(self, features):
        if features.shape[1] < self.max_len:
            pad_width = self.max_len - features.shape[1]
            features = np.pad(features, ((0, 0), (0, pad_width)), mode='constant')
        else:
            features = features[:, :self.max_len]
        return features
    
    def extract_all_features(self, audio):
        mfcc_features = self.extract_mfcc(audio)
        mel_features = self.extract_mel_spectrogram(audio)
        combined = np.concatenate([mfcc_features, mel_features], axis=0)
        combined = self.normalize_length(combined)
        return combined
    
    def augment_audio(self, audio):
        """Hafif veri artırma"""
        augmented = [audio]
        
        if config.USE_AUGMENTATION and np.random.random() > 0.5:
            # Sadece hafif gürültü
            noise = np.random.randn(len(audio))
            augmented.append(audio + 0.002 * noise)
        
        return augmented[:config.AUGMENTATION_FACTOR + 1]

extractor = AudioFeatureExtractor(
    sr=config.SAMPLE_RATE,
    duration=config.DURATION,
    n_mfcc=config.N_MFCC,
    n_mels=config.N_MELS
)

def load_and_process_audio(file_path):
    try:
        audio, _ = librosa.load(file_path, sr=config.SAMPLE_RATE, duration=config.DURATION)
        return audio
    except Exception as e:
        return None

# =============================================================================
# DENGEL VERİ SETİ HAZIRLAMA - ÇOK ÖNEMLİ!
# =============================================================================
print("\n[4/7] Dengeli veri seti hazırlanıyor...")

def prepare_balanced_dataset(audio_dir, protocol_df, max_samples):
    """DENGELI veri seti hazırla"""
    X = []
    y = []
    
    # Her sınıftan EŞİT sayıda örnek al
    max_per_class = max_samples // 2
    
    print(f"   Her sınıftan {max_per_class} örnek alınacak...")
    
    # Gerçek ve sahte dosyaları ayır
    real_files = protocol_df[protocol_df['label'] == 0].sample(frac=1, random_state=42)
    fake_files = protocol_df[protocol_df['label'] == 1].sample(frac=1, random_state=42)
    
    # Gerçek sesler
    real_count = 0
    print("\n   Gerçek sesler işleniyor...")
    for idx, row in real_files.iterrows():
        if real_count >= max_per_class:
            break
            
        file_path = os.path.join(audio_dir, row['file_name'] + '.flac')
        if os.path.exists(file_path):
            audio = load_and_process_audio(file_path)
            if audio is not None:
                augmented = extractor.augment_audio(audio)
                for aug_audio in augmented:
                    features = extractor.extract_all_features(aug_audio)
                    X.append(features)
                    y.append(0)
                    real_count += 1
                    
                    if real_count % 500 == 0:
                        print(f"      Gerçek: {real_count}/{max_per_class}")
                    
                    if real_count >= max_per_class:
                        break
    
    # Sahte sesler
    fake_count = 0
    print("\n   Sahte sesler işleniyor...")
    for idx, row in fake_files.iterrows():
        if fake_count >= max_per_class:
            break
            
        file_path = os.path.join(audio_dir, row['file_name'] + '.flac')
        if os.path.exists(file_path):
            audio = load_and_process_audio(file_path)
            if audio is not None:
                augmented = extractor.augment_audio(audio)
                for aug_audio in augmented:
                    features = extractor.extract_all_features(aug_audio)
                    X.append(features)
                    y.append(1)
                    fake_count += 1
                    
                    if fake_count % 500 == 0:
                        print(f"      Sahte: {fake_count}/{max_per_class}")
                    
                    if fake_count >= max_per_class:
                        break
    
    X = np.array(X)
    y = np.array(y)
    
    # Shuffle
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    print(f"\n   ✓ Toplam: {len(X)}")
    print(f"   ✓ Gerçek: {np.sum(y == 0)} (%{np.sum(y == 0)/len(y)*100:.1f})")
    print(f"   ✓ Sahte: {np.sum(y == 1)} (%{np.sum(y == 1)/len(y)*100:.1f})")
    
    return X, y

X_train, y_train = prepare_balanced_dataset(TRAIN_DIR, train_protocol, config.MAX_SAMPLES_TRAIN)
X_dev, y_dev = prepare_balanced_dataset(DEV_DIR, dev_protocol, config.MAX_SAMPLES_DEV)

# Train'i validation'a böl
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

print(f"\n✓ Bölünme:")
print(f"   Train: {len(X_train)} (Gerçek: {np.sum(y_train==0)}, Sahte: {np.sum(y_train==1)})")
print(f"   Val: {len(X_val)} (Gerçek: {np.sum(y_val==0)}, Sahte: {np.sum(y_val==1)})")
print(f"   Test: {len(X_dev)} (Gerçek: {np.sum(y_dev==0)}, Sahte: {np.sum(y_dev==1)})")

# =============================================================================
# REGULARIZED MODEL
# =============================================================================
print("\n[5/7] Overfitting önleyici model oluşturuluyor...")

def build_regularized_model(input_shape):
    """Güçlü regularization ile model"""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Reshape((*input_shape, 1)),
        
        # Blok 1 - Basit
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=regularizers.l2(config.L2_RATE)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(config.DROPOUT_RATE),
        
        # Blok 2
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=regularizers.l2(config.L2_RATE)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(config.DROPOUT_RATE),
        
        # Blok 3
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=regularizers.l2(config.L2_RATE)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(config.DROPOUT_RATE),
        
        # Global pooling - overfitting azaltır
        layers.GlobalAveragePooling2D(),
        
        # Basit dense
        layers.Dense(128, kernel_regularizer=regularizers.l2(config.L2_RATE)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(config.DROPOUT_RATE),
        
        layers.Dense(1, activation='sigmoid')
    ])
    
    return model

input_shape = (X_train.shape[1], X_train.shape[2])
model = build_regularized_model(input_shape)

X_train = X_train.reshape(-1, *input_shape, 1)
X_val = X_val.reshape(-1, *input_shape, 1)
X_dev = X_dev.reshape(-1, *input_shape, 1)

# Class weights - dengesizlik varsa
class_weights = None
if config.BALANCE_CLASSES:
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights = {i: class_weights[i] for i in range(len(class_weights))}
    print(f"\n✓ Class weights: {class_weights}")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall(), keras.metrics.AUC()]
)

print("\n📊 Model:")
model.summary()
print(f"\n✓ Parametreler: {model.count_params():,}")

# =============================================================================
# EĞİTİM
# =============================================================================
print("\n[6/7] Eğitim başlıyor...")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
model_path = os.path.join(config.SAVE_DIR, f"balanced_model_{timestamp}.h5")

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=1e-7,
        verbose=1
    ),
    keras.callbacks.ModelCheckpoint(
        filepath=model_path,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=config.EPOCHS,
    batch_size=config.BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# =============================================================================
# DEĞERLENDİRME
# =============================================================================
print("\n[7/7] Değerlendirme...")

y_pred_proba = model.predict(X_dev, verbose=0)
y_pred = (y_pred_proba > 0.5).astype(int).flatten()

print("\n" + "=" * 80)
print("TEST SONUÇLARI (Dengeli Veri)")
print("=" * 80)

test_results = model.evaluate(X_dev, y_dev, verbose=0)
print(f"\n✓ Accuracy: {test_results[1]:.4f}")
print(f"✓ Precision: {test_results[2]:.4f}")
print(f"✓ Recall: {test_results[3]:.4f}")
print(f"✓ AUC: {test_results[4]:.4f}")

roc_auc = roc_auc_score(y_dev, y_pred_proba)
print(f"✓ ROC-AUC: {roc_auc:.4f}")

print("\n📊 Classification Report:")
print(classification_report(y_dev, y_pred, target_names=['Gerçek', 'Sahte']))

cm = confusion_matrix(y_dev, y_pred)
print("\n📈 Confusion Matrix:")
print(cm)
print(f"\n  TN (Gerçeği gerçek): {cm[0][0]}")
print(f"  FP (Gerçeği sahte): {cm[0][1]}")
print(f"  FN (Sahteyi gerçek): {cm[1][0]}")
print(f"  TP (Sahteyi sahte): {cm[1][1]}")

# Grafikler
fig = plt.figure(figsize=(16, 10))

# Accuracy
plt.subplot(2, 3, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Val')
plt.title('Accuracy')
plt.legend()
plt.grid(True)

# Loss
plt.subplot(2, 3, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.title('Loss')
plt.legend()
plt.grid(True)

# Precision
plt.subplot(2, 3, 3)
plt.plot(history.history['precision'], label='Train')
plt.plot(history.history['val_precision'], label='Val')
plt.title('Precision')
plt.legend()
plt.grid(True)

# Recall
plt.subplot(2, 3, 4)
plt.plot(history.history['recall'], label='Train')
plt.plot(history.history['val_recall'], label='Val')
plt.title('Recall')
plt.legend()
plt.grid(True)

# AUC
plt.subplot(2, 3, 5)
plt.plot(history.history['auc'], label='Train')
plt.plot(history.history['val_auc'], label='Val')
plt.title('AUC')
plt.legend()
plt.grid(True)

# ROC
plt.subplot(2, 3, 6)
fpr, tpr, _ = roc_curve(y_dev, y_pred_proba)
plt.plot(fpr, tpr, label=f'AUC={roc_auc:.3f}')
plt.plot([0,1], [0,1], 'k--')
plt.title('ROC Curve')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(f'balanced_results_{timestamp}.png', dpi=300)
print(f"\n✓ Grafikler kaydedildi")

model.save('asvspoof_model.h5')
print("✓ Model 'asvspoof_model.h5' olarak kaydedildi")

print("\n" + "=" * 80)
print("✅ EĞİTİM TAMAMLANDI!")
print("=" * 80)
print("\n⚠️  ÖNEMLİ DEĞİŞİKLİKLER:")
print("   • Dengeli veri seti (50-50)")
print("   • Güçlü regularization")
print("   • Daha küçük model")
print("   • Class weights")
print("\n📊 Beklenen Sonuç:")
print("   • Accuracy: %75-85 (dengeli)")
print("   • Gerçek hayatta daha iyi performans")
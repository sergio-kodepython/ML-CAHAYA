import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
import joblib 
import numpy as np

# --- Konfigurasi ---
DATASET_PATH = 'dataset_cahaya.csv'
MODEL_FILENAME = 'ldr_classifier_model.pkl'

# Definisikan pemetaan label (harus sama persis saat Anda memberi label data)
# Gelap: 0, Redup: 1, Terang: 2
LABEL_MAPPING = {'Gelap': 0, 'Redup': 1, 'Terang': 2}
REVERSE_MAPPING = {v: k for k, v in LABEL_MAPPING.items()}


## ----------------------------------------------------
## A. MEMUAT DATA & PREPROCESSING
## ----------------------------------------------------
print("1. Memuat dan Memproses Data...")
try:
   # Memuat dataset Anda
   df = pd.read_csv(DATASET_PATH, sep=';')

# ==========================================================
# BARIS TAMBAHAN: Membersihkan spasi yang tidak terlihat dari semua nama kolom
   df.columns = df.columns.str.strip() 
   print("Kolom yang Ditemukan:", df.columns.tolist())
# ==========================================================

# Encoding Label (Sekarang harusnya bisa menemukan kolom 'label' yang sudah bersih)

# ... (lanjutkan kode Anda)
except FileNotFoundError:
    print(f"ERROR: File dataset tidak ditemukan di: {DATASET_PATH}")
    exit()

# Encoding Label (Mengubah teks menjadi angka)
df['label_encoded'] = df['label'].map(LABEL_MAPPING)

# Tentukan Fitur (X) dan Target (y)
X = df[['ldr_value']] 
y = df['label_encoded']

# Split data menjadi Training (80%) dan Testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"   - Total Data: {len(df)} baris")
print(f"   - Data Training: {len(X_train)} baris, Data Testing: {len(X_test)} baris")

## ----------------------------------------------------
## B. TRAINING MODEL (Decision Tree Classifier)
## ----------------------------------------------------
print("\n2. Melatih Model Decision Tree...")
# Inisialisasi dan latih model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
print("   - Model berhasil dilatih.")

## ----------------------------------------------------
## C. EVALUASI MODEL (Wajib Laporan)
## ----------------------------------------------------
print("\n3. Evaluasi Model...")
y_pred = model.predict(X_test)

# 1. Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"   - 1. Accuracy: {accuracy:.4f}") # Wajib dalam laporan [cite: 78]

# 2. Precision
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
print(f"   - 2. Precision: {precision:.4f}") # Wajib dalam laporan [cite: 79]

# 3. F1-Score (Menggunakan F1-Score sebagai pengganti Recall)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
print(f"   - 3. F1-Score: {f1:.4f}") # Wajib dalam laporan [cite: 80]

# 4. Confusion Matrix (Wajib Laporan)
cm = confusion_matrix(y_test, y_pred)
print("\n   - 4. Confusion Matrix (Wajib dalam laporan): [cite: 81]")
print("     (Baris=Aktual | Kolom=Prediksi)")
print(cm)
print(f"     Kelas: 0={REVERSE_MAPPING[0]}, 1={REVERSE_MAPPING[1]}, 2={REVERSE_MAPPING[2]}")

## ----------------------------------------------------
## D. SIMPAN MODEL & HASIL INFERENCE CONTOH
## ----------------------------------------------------
print("\n4. Menyimpan Model...")
joblib.dump(model, MODEL_FILENAME) # Wajib disimpan untuk deployment
print(f"   - Model klasifikasi telah disimpan sebagai '{MODEL_FILENAME}'")

# Contoh Prediksi (Untuk memverifikasi hasilnya)
sample_ldr = [[3600], [1450], [400]]
print("\n5. Contoh Uji Prediksi:")
for ldr_val in sample_ldr:
    prediction = model.predict(np.array(ldr_val).reshape(1, -1))[0]
    predicted_label = REVERSE_MAPPING[prediction]
    print(f"   - Nilai LDR {ldr_val[0]} -> Prediksi: {predicted_label}")
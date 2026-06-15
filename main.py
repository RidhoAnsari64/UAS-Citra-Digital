import cv2
import face_recognition
import numpy as np
import os
from sklearn.svm import SVC

# =====================================================================
# TAHAP 3A: LOADING DATASET & TRAINING SECARA FORMAL (HYBRID DLIB + SVM)
# =====================================================================
X_train = [] # Tempat menyimpan semua koordinat wajah (128-dimensi)
y_train = [] # Tempat menyimpan label nama orang

path_dataset = 'dataset'

print("[INFO] Memulai ekstraksi ciri wajah dari dataset...")

if os.path.exists(path_dataset):
    for nama_orang in os.listdir(path_dataset):
        folder_orang = os.path.join(path_dataset, nama_orang)
        
        if os.path.isdir(folder_orang):
            print(f"> Memproses dataset untuk: {nama_orang.replace('_', ' ')}")
            for nama_foto in os.listdir(folder_orang):
                path_foto = os.path.join(folder_orang, nama_foto)
                
                try:
                    gambar = face_recognition.load_image_file(path_foto)
                    encodings = face_recognition.face_encodings(gambar)
                    
                    if len(encodings) > 0:
                        X_train.append(encodings[0])
                        y_train.append(nama_orang.replace('_', ' '))
                    else:
                        # Diabaikan diam-diam agar log terminal tetap bersih saat memproses ratusan foto
                        pass
                except Exception:
                    pass
                    
    print(f"[SUKSES] Berhasil mengekstrak total {len(X_train)} sampel wajah.")
else:
    print(f"[❌ ERROR] Folder '{path_dataset}' tidak ditemukan!")
    exit()

# --- PROSES TRAINING MODEL SVM ---
print("[INFO] Melatih klasifikator SVM (Support Vector Machine)...")
# Menggunakan kernel 'linear' dan probability=True agar model bisa mengeluarkan persentase akurasi
clf = SVC(kernel='linear', probability=True, C=1.0)
clf.fit(X_train, y_train)
print("[SUKSES] Model SVM selesai dilatih dan siap digunakan!\n")


# =====================================================================
# TAHAP 3B: INSTANSIASI WEBCAM & PROSES PREDIKSI REAL-TIME (1 BORDER)
# =====================================================================
video_capture = cv2.VideoCapture(0)

if not video_capture.isOpened():
    print("[❌ ERROR] Kamera laptop tidak dapat diakses!")
else:
    print("[INFO] Kamera aktif. Tekan 'q' pada keyboard untuk keluar.")

    while True:
        ret, frame = video_capture.read()
        if not ret:
            break

        # Perkecil ukuran frame ke 1/4 agar komputasi real-time tetap lancar di CPU
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Deteksi letak wajah di kamera
        face_locations = face_recognition.face_locations(rgb_small_frame, model='hog')
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        # Hanya ambil 1 wajah utama/terdekat saja yang diproses oleh sistem
        if len(face_locations) > 0 and len(face_encodings) > 0:
            top, right, bottom, left = face_locations[0]
            face_encoding = face_encodings[0]
            
            name = "Tidak Dikenal"
            confidence_text = ""

            # Melakukan prediksi probabilitas menggunakan model SVM yang sudah dilatih
            predictions = clf.predict_proba([face_encoding])
            best_match_idx = np.argmax(predictions)
            accuracy = predictions[0][best_match_idx] * 100 # Konversi ke persen

            # AMBANG BATAS AMAN (Threshold): 
            # Jika tingkat keyakinan SVM di bawah 70%, labeli sebagai 'Tidak Dikenal' untuk mencegah salah tebak
            threshold_confidence = 70.0 
            
            if accuracy >= threshold_confidence:
                name = clf.classes_[best_match_idx]
                confidence_text = f"Akurasi: {accuracy:.1f}%"
            else:
                name = "Tidak Dikenal"
                confidence_text = f"Keyakinan Rendah ({accuracy:.1f}%)"

            # Mengembalikan skala koordinat ke ukuran asli (dikali 4)
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # --- VISUALISASI GRAFIS (1 BORDER) ---
            # 1. Gambar Kotak Pembungkus Wajah (Warna Hijau)
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            
            # 2. Gambar Latar Belakang Label Nama (Ditinggikan sedikit agar muat 2 baris teks)
            cv2.rectangle(frame, (left, bottom - 45), (right, bottom), (0, 255, 0), cv2.FILLED)
            
            # 3. Tulis Nama Target (Baris Atas)
            cv2.putText(frame, name, (left + 6, bottom - 26), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 0, 0), 1)
            
            # 4. Tulis Nilai Akurasi Eksak SVM (Baris Bawah)
            cv2.putText(frame, confidence_text, (left + 6, bottom - 8), cv2.FONT_HERSHEY_DUPLEX, 0.45, (0, 0, 0), 1)

        # Tampilkan hasil visualisasi ke layar laptop
        cv2.imshow('UAS Pengolahan Citra Digital - Hybrid Dlib + SVM (Single Border)', frame)

        # Tekan tombol 'q' untuk menutup aplikasi secara bersih
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()
    print("[INFO] Program selesai ditutup.")
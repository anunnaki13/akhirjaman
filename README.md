# Clipper AI Shorts Generator

Clipper AI adalah aplikasi web bertenaga AI untuk memotong video panjang (misalnya dari YouTube) menjadi klip horizontal/vertikal (9:16 Shorts) yang menarik. Aplikasi ini menganalisis transkrip video menggunakan AI (OpenRouter & Groq), mendeteksi momen-momen viral, melacak wajah pembicara secara otomatis (auto-reframe menggunakan OpenCV DNN), dan menambahkan voiceover (TTS) serta subtitle karaoke yang tersinkronisasi.

---

## 🚀 Fitur Utama & Perbaikan Terbaru

1. **Auto-Reframe & Dynamic Split Screen (Terbaru):**
   * **Single Speaker:** Melacak wajah secara dinamis dan memotong video menjadi aspek rasio 9:16.
   * **Multi Speaker (Split Screen Atas-Bawah):** Jika terdeteksi 2 orang berbicara berjauhan, layar otomatis terbagi dua secara presisi dengan aspek rasio masing-masing **9:8** terpusat pada wajah.
   * **Identity Tracking:** Pembicara kiri diposisikan di layar atas secara konsisten, dan pembicara kanan di layar bawah, menghindari glitch "saling tertukar" atau sambungan patah.

2. **Edge TTS Integration (Terbaru - Gratis & Tanpa API Key):**
   * Menggunakan suara sintetis neural kelas tinggi milik Microsoft Edge secara online tanpa membutuhkan API Key atau kuota berbayar.
   * **Bahasa Indonesia:** Suara `Ardi (Male)` 🇮🇩 dan `Gadis (Female)` 🇮🇩 yang sangat natural.
   * **Bahasa Inggris:** Suara `Andrew (Male)` 🇺🇸, `Emma (Female)` 🇺🇸, `Ryan (Male)` 🇬🇧, dan `Brian (Deep Male)` 🇺🇸.

3. **Karaoke Subtitle Sync (Terbaru):**
   * Subtitle karaoke yang dihasilkan kini memiliki sinkronisasi per-kata (*word-level sync*) yang lebih ketat dengan audio.
   * Format teks ASS soft-wrapped agar tidak meluber keluar area layar.

4. **Title Bar Auto-Wrapping (Terbaru):**
   * Judul di bagian atas video kini disesuaikan ukurannya (menggunakan font 38px dengan padding dinamis) dan otomatis melakukan *line break* (turun baris/enter) jika teks judul terlalu panjang, mencegah teks terpotong di tepi kiri/kanan layar.

---

## 📂 Struktur Direktori Project

```text
clipper/
├── app.py                  # API Backend (FastAPI, Uvicorn, antrean Job)
├── reframe.py              # Logika Face Detection, Cropping, rendering FFmpeg, dan ASS Subtitles
├── README.md               # Dokumentasi project (File ini)
├── .gitignore              # Mengabaikan venv, cache, dan API keys sensitif
├── models/
│   ├── deploy.prototxt     # Konfigurasi model deteksi wajah Caffe
│   └── res10_300x300_ssd_iter_140000.caffemodel  # Weights model deteksi wajah (SSD ResNet-10)
├── templates/
│   └── index.html          # Frontend UI (Responsive, Modern Dark Theme)
└── static/                 # Folder output hasil render video (diabaikan oleh git)
```

---

## 💻 Panduan Menjalankan Project di Lokal

### 1. Prasyarat System (System Requirements)
Pastikan komputer Anda sudah terinstal:
* **Python 3.10+**
* **FFmpeg** (pastikan executable `ffmpeg` dan `ffprobe` dapat diakses dari terminal/PATH Anda).

### 2. Persiapan Virtual Environment
Buka terminal di dalam folder project `/clipper`:

```bash
# Membuat virtual environment
python3 -m venv venv

# Mengaktifkan virtual environment
# Di Linux/macOS:
source venv/bin/activate
# Di Windows (CMD):
venv\Scripts\activate.bat
# Di Windows (PowerShell):
venv\Scripts\Activate.ps1
```

### 3. Instalasi Dependencies
Instal library Python yang dibutuhkan:

```bash
pip install --upgrade pip
pip install fastapi uvicorn httpx pydantic opencv-python numpy edge-tts python-multipart
```
> **Catatan:** Model deteksi wajah menggunakan OpenCV DNN (sudah termasuk dalam package `opencv-python`), sehingga Anda tidak perlu menginstal CUDA/PyTorch yang berat.

### 4. Menjalankan Aplikasi
Jalankan server menggunakan Uvicorn:

```bash
python -m uvicorn app:app --host 0.0.0.0 --port 8080 --reload
```

Aplikasi dapat diakses lewat web browser pada alamat: **`http://localhost:8080`**

---

## 🔑 Kunci API yang Dibutuhkan di UI
Saat pertama kali membuka halaman web UI aplikasi, Anda akan diminta memasukkan API Key berikut:
1. **OpenRouter API Key:** Digunakan untuk memanggil model Gemini 2.5 Pro untuk analisis transkrip dan pemotongan momen terbaik.
2. **Groq API Key:** Digunakan untuk transkripsi audio berkecapatan tinggi menggunakan model Whisper-large-v3.
3. **Gemini/ElevenLabs API Key:** (Opsional) Hanya jika Anda ingin menggunakan opsi voiceover dari Google Gemini TTS atau ElevenLabs. Jika memilih **Edge TTS**, kolom kunci ini **bisa dikosongkan**.

---

## 🛠️ Detail Logika Perubahan Penting

### A. Dynamic Split Screen (`reframe.py`)
Dalam `reframe_video_clip` di [reframe.py](file:///home/damnation/yt/clipper/reframe.py):
* Jika terdeteksi 2 wajah dengan jarak horizontal lebih dari 18% lebar video (`SPLIT = 0.18`), sistem akan membagi video menjadi 2 bagian (atas dan bawah).
* Setiap bagian di-crop dengan ukuran `split_crop_w` dan `split_crop_h` yang disesuaikan secara dinamis dari posisi X dan Y wajah pembicara, memberikan ruang atas (*headroom*) sebesar 35% agar kepala pembicara tidak terpotong.
* Posisi crop di-smoothing dengan faktor peluruhan `AD = 0.07` agar gerakan kamera saat mengikuti wajah pembicara terlihat halus.

### B. Microsoft Edge TTS (`app.py`)
Dalam `tts_with_edge` di [app.py](file:///home/damnation/yt/clipper/app.py):
* Memanfaatkan modul `edge_tts.Communicate(text, voice)` untuk melakukan streaming audio langsung dari server Microsoft dalam format MP3.
* Tidak memerlukan setup server lokal maupun download bobot model yang besar, menjadikannya sangat bersahabat untuk komputer berspesifikasi rendah/VPS.

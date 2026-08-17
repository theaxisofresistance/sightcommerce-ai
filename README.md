# SightCommerce AI — YOLO11n Baseline

Baseline vision memakai **YOLO11n pretrained** (`yolo11n.pt`) tanpa fine-tuning.

## Runtime flow

```text
Video / CCTV
    ↓
YOLO11n pretrained
(person detection)
    ↓
ByteTrack
    ↓
Track ID + trajectory
    ↓
Zone Event Engine
    ↓
EXPOSED / APPROACHED / DWELL / INTERACTED_PROXY / DEEP_DWELL
    ↓
Physical Clickstream
    ↓
Domain Adapter
Grocery / Fashion / Electronics / Automotive
    ↓
Business Metrics + Recommendations
```

`INTERACTED_PROXY` bukan action recognition. Pada baseline, event ini dihasilkan dari
tracked person yang berada cukup lama di product/display zone. Ini sengaja dibuat
sebagai baseline yang transparan sebelum fine-tuning.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Pada penggunaan pertama, Ultralytics dapat mengunduh weight `yolo11n.pt`.

## Input video

Tab `Video Analyzer` sekarang mendukung dua sumber:
- upload file lokal (`.mp4`, `.mov`, `.avi`, `.mkv`)
- URL YouTube yang akan diunduh sementara sebelum dianalisis

Untuk sumber YouTube, pastikan dependency `yt-dlp` ikut terpasang lewat `pip install -r requirements.txt`.

`Product / Display zone` sekarang punya dua mode:
- `Manual ROI`: zone ditentukan dari slider
- `Auto-infer from traffic`: zone diperkirakan otomatis dari kepadatan posisi pengunjung pada awal video
- `COCO proxy object`: zone dibentuk dari kelas objek bawaan COCO yang tersedia di YOLO, misalnya `refrigerator`
- `Custom shelf model`: zone dibentuk dari model deteksi atau segmentasi shelf hasil training Anda sendiri

Mode auto adalah heuristik baseline. Ia cocok untuk video dengan kamera statis dan area display yang memang menjadi hotspot interaksi. Jika kamera bergerak atau layout sangat kompleks, hasil auto zone bisa kurang presisi.

Catatan penting: model COCO bawaan YOLO tidak punya kelas `shelf` atau `display rack`. Jadi shelf tidak bisa dideteksi langsung dari model standar. Yang bisa dipakai hanya objek proxy yang memang ada di COCO.

Jika Anda sudah melatih model `shelf` sendiri, gunakan mode `Custom shelf model` dan arahkan ke file weight seperti `runs/segment/shelf/weights/best.pt`. Jika model itu segmentation, aplikasi akan memakai polygon mask shelf sebagai zone; jika model itu detection, aplikasi akan memakai bounding box shelf.

Setelah analisis, aplikasi juga bisa merender `watch video` beranotasi yang menampilkan:
- bounding box tiap person yang terdeteksi
- ID tracking ByteTrack
- product/display zone
- physical events per track saat event terjadi

## Domain mode

Dropdown dashboard:
- Supermarket / Grocery
- Fashion / Clothing
- Electronics
- Automotive Showroom

Vision core tetap sama. Yang berubah hanya threshold dan interpretasi business metric.

## Fine-tuning tools

Folder `tools/finetune/` tetap dipisahkan dari baseline.

RetailAction downloader:

```bash
python tools/finetune/download_retailaction.py
```

Default maksimum: **10 video** dari split `validation`.

Segmentation training dengan dataset publik:

```bash
python tools/finetune/train_yolo_seg_public.py
python tools/finetune/train_yolo_seg_public.py --data coco128-seg.yaml --epochs 20
```

Tool ini memakai `yolo11n-seg.pt` dan dataset publik Ultralytics seperti `coco8-seg` atau `coco128-seg` untuk memverifikasi pipeline training segmentation end-to-end.

Catatan: dataset publik COCO segmentation tidak punya kelas `shelf`. Jadi tool ini cocok untuk membuktikan workflow `YOLO11-seg` berjalan. Untuk shelf segmentation sungguhan, siapkan dataset polygon sendiri lalu pakai YAML seperti [tools/finetune/example_seg_data.yaml](/Volumes/Transcend/sightcommerce_yolo11n/tools/finetune/example_seg_data.yaml).

Fine-tuning baseline tidak diwajibkan untuk menjalankan aplikasi ini.

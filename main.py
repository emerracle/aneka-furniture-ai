import os
import json
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Load environment variables dari .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY belum diatur di file .env!")

client = genai.Client(api_key=api_key)

# 2. Inisialisasi Aplikasi FastAPI
app = FastAPI(
    title="Aneka Furniture AI Service",
    description="REST API Layanan AI (Ekstraksi Spesifikasi Custom & Generative AI) - Tim A26-CS022",
    version="1.0.0"
)

# 3. Konfigurasi CORS agar bisa diakses oleh Front-End / Back-End Full-Stack
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 4. Skema Request & Response (Pydantic)
class InputPesananRequest(BaseModel):
    teks_pesanan: str = Field(
        ..., 
        min_length=5, 
        description="Teks chat atau catatan pesanan mentah dari pelanggan"
    )

class HasilEkstraksiPesanan(BaseModel):
    nama_pelanggan: str | None = Field(description="Nama pelanggan jika disebutkan, jika tidak isi null")
    nama_produk: str = Field(description="Jenis atau nama furnitur yang dipesan")
    ukuran: str | None = Field(description="Dimensi atau ukuran produk")
    bahan: str | None = Field(description="Material kayu atau bahan pelapis")
    warna_finishing: str | None = Field(description="Warna atau jenis finishing yang diminta")
    nominal_dp: int | None = Field(description="Nominal uang muka (DP) dalam angka rupiah tanpa titik/koma")
    target_pengiriman: str | None = Field(description="Target tanggal atau estimasi waktu pengiriman")
    catatan_khusus: str | None = Field(description="Detail tambahan seperti model laci, cermin, engsel, dll.")
    ringkasan_spesifikasi: str = Field(description="Ringkasan spesifikasi produk yang padat (1-2 kalimat) untuk tim produksi")
    draf_pesan_konfirmasi: str = Field(description="Draf pesan WhatsApp yang sopan untuk mengonfirmasi detail pesanan & DP ke pelanggan")

# 5. Endpoint Health Check
@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "Aneka Furniture AI API",
        "model": "gemini-3.5-flash-lite"
    }

# 6. Endpoint Utama Ekstraksi & Generative AI
@app.post("/api/extract-order", response_model=HasilEkstraksiPesanan)
def extract_order(request: InputPesananRequest):
    try:
        prompt = f"""
        Kamu adalah asisten admin untuk toko furnitur custom 'Aneka Furniture'.
        Tugasmu adalah mengekstrak informasi dari teks catatan/chat pesanan pelanggan berikut ini ke dalam format terstruktur.
        Pastikan tidak mengarang data yang tidak disebutkan di teks (gunakan null jika informasi tidak tersedia).

        Teks Pesanan Mentah:
        \"\"\"{request.teks_pesanan}\"\"\"
        """

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=HasilEkstraksiPesanan,
                temperature=0.2,
            ),
        )
        return json.loads(response.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memproses permintaan AI: {str(e)}")
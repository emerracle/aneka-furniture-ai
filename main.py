import os
import json
import traceback
import joblib
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

# Load model ML dengan pengaman agar server tetap hidup jika gagal load
MODEL_PATH = "model_complexity.joblib"
ml_model = None
ml_features = []
ml_load_error = None

try:
    if os.path.exists(MODEL_PATH):
        ml_artifact = joblib.load(MODEL_PATH)
        ml_model = ml_artifact["model"]
        ml_features = ml_artifact["features"]
    else:
        ml_load_error = "File model_complexity.joblib tidak ditemukan."
except Exception as e:
    ml_load_error = f"{type(e).__name__}: {str(e)}"

app = FastAPI(
    title="Aneka Furniture AI Service",
    description="REST API Layanan Generative AI & Machine Learning - Tim A26-CS022",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class InputPesananRequest(BaseModel):
    teks_pesanan: str = Field(..., min_length=5, max_length=4000)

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

class InputKompleksitasRequest(BaseModel):
    customer_segment: str = Field(..., example="Retail")
    product_category: str = Field(..., example="Bedroom")
    product_type: str = Field(..., example="Wardrobe")
    material_type: str = Field(..., example="Plywood")
    is_custom: str | int | bool = Field(..., example="Yes")
    finishing_level: str = Field(..., example="High")
    length_cm: float = Field(..., example=150.0)
    width_cm: float = Field(..., example=60.0)
    height_cm: float = Field(..., example=220.0)
    panel_count: int = Field(..., example=8)
    quantity: int = Field(..., example=1)
    design_revision: int = Field(..., example=2)
    assembly_service_requested: str | int | bool = Field(..., example="Yes")
    delivery_deadline_days: int = Field(..., example=14)

class HasilPrediksiKompleksitas(BaseModel):
    complexity_class: str
    probabilities: dict[str, float]

@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "Aneka Furniture AI API",
        "genai_ready": client is not None,
        "ml_model_loaded": ml_model is not None,
        "ml_error": ml_load_error
    }

@app.post("/api/extract-order", response_model=HasilEkstraksiPesanan)
def extract_order(request: InputPesananRequest):
    if client is None:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY belum terpasang di server.")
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
        raise HTTPException(status_code=500, detail=f"Gagal memproses GenAI: {str(e)}")

@app.post("/api/predict-complexity", response_model=HasilPrediksiKompleksitas)
def predict_complexity(request: InputKompleksitasRequest):
    if ml_model is None:
        raise HTTPException(status_code=503, detail=f"Model ML tidak siap: {ml_load_error}")
    try:
        input_dict = request.model_dump()
        # Susun urutan fitur sesuai ml_features tanpa pandas
        row_values = [[input_dict[feat] for feat in ml_features]]

        pred_label = str(ml_model.predict(row_values)[0])
        proba_values = ml_model.predict_proba(row_values)[0]
        proba_dict = {
            str(cls): round(float(prob), 4)
            for cls, prob in zip(ml_model.classes_, proba_values)
        }

        return {
            "complexity_class": pred_label,
            "probabilities": proba_dict
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memproses prediksi ML: {str(e)}")
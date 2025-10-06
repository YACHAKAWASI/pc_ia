import os
import re
import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

PDF_PATH = "data/articulo.pdf"

# --- 1) Extraer texto por páginas ---
doc = fitz.open(PDF_PATH)
paginas = []
for i in range(len(doc)):
    txt = doc[i].get_text("text")
    txt = re.sub(r'\s+', ' ', txt).strip()
    if txt:
        paginas.append({"page": i+1, "text": txt})
doc.close()

if not paginas:
    raise RuntimeError("No se extrajo texto del PDF. Verifica el archivo.")

# --- 2) Chunking simple por página (fragmentos ~600-900 caracteres) ---
def chunk_text(text, size=800, overlap=120):
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        # expandir hasta el final de una oración si es posible
        punto = text.rfind('.', start, end)
        if punto != -1 and punto > start + 200:  # evita cortes muy cortos
            end = punto + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = max(end - overlap, end)  # solape
    return chunks

fragmentos = []
for p in paginas:
    for frag in chunk_text(p["text"]):
        fragmentos.append({
            "page": p["page"],
            "text": frag
        })

# --- 3) Embeddings con Sentence-Transformers ---
modelo = SentenceTransformer("all-MiniLM-L6-v2")
embs = modelo.encode([f["text"] for f in fragmentos], normalize_embeddings=True)

# --- 4) Índice FAISS (cosine via inner product con vectores normalizados) ---
dim = embs.shape[1]
index = faiss.IndexFlatIP(dim)  # IP con vectores normalizados = coseno
index.add(np.array(embs, dtype=np.float32))

# --- 5) Consulta ---
consulta = "arquitectura de ROS 2"
q = modelo.encode([consulta], normalize_embeddings=True).astype(np.float32)
dist, idx = index.search(q, k=5)

print("\n🔎 Consulta:", consulta)
print("📄 Resultados más relevantes:\n")
for rank, i in enumerate(idx[0], start=1):
    if i == -1: 
        continue
    frag = fragmentos[i]
    score = float(dist[0][rank-1])
    # resaltar término aproximado en minúsculas
    texto = frag["text"]
    contexto = texto
    # recortar para impresión (máx ~400 chars)
    if len(contexto) > 400:
        contexto = contexto[:400] + " ..."
    print(f"{rank}) Página {frag['page']} | score={score:.3f}")
    print(contexto)
    print("-" * 80)

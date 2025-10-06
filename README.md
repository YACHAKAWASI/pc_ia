# 🧠 Proyecto: Buscador Semántico de PDFs con Embeddings (on-premise)

## 📋 Descripción
Este proyecto implementa un buscador semántico local (*on-premise*) que permite encontrar información dentro de documentos PDF por **significado**, no por coincidencia exacta de palabras.

Usa:
- **Sentence-Transformers** → genera embeddings (vectores semánticos del texto).  
- **FAISS** → base de datos vectorial local, para búsquedas rápidas.  
- **PyMuPDF (fitz)** → extrae texto de PDFs.  
- **Python 3 + entorno virtual (venv)** → entorno aislado y reproducible.  

---

## ⚙️ Requisitos del sistema
- Ubuntu 22.04  
- Python 3.10 o superior  
- 2 GB RAM (mínimo recomendado)  
- Acceso a internet (solo la primera vez, para descargar el modelo)  

---

## 🧩 Instalación paso a paso

```bash
mkdir pc_ia && cd pc_ia
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install sentence-transformers faiss-cpu pymupdf
mkdir data
# (Coloca aquí tus PDFs, por ejemplo: data/articulo.pdf)

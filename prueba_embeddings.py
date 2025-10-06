from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Cargar modelo de embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')

# Textos de ejemplo
documentos = [
    "El robot no pudo enviar mensajes al servidor ROS.",
    "Se calibraron correctamente los sensores del brazo.",
    "Error de comunicación entre los nodos del sistema.",
    "El sistema operativo se actualizó con éxito."
]

# Crear embeddings
embeddings = model.encode(documentos)

# Crear índice FAISS
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(np.array(embeddings))

# Consulta de prueba
consulta = "problemas de comunicación en el robot"
consulta_vec = model.encode([consulta])

# Buscar resultados similares
distancias, indices = index.search(np.array(consulta_vec), k=2)

print("\n🔍 Resultados más similares:")
for i in indices[0]:
    print(" -", documentos[i])

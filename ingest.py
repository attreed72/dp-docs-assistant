import os
import chromadb
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import config

PRODUCTS = ["avamar", "networker", "powerprotect", "cyber-recovery", "data-domain"]

def file_meta(path):
    name = os.path.basename(path)
    product = next((p for p in PRODUCTS if p in name.lower()), "other")
    return {"file_name": name, "product": product}

Settings.embed_model = OllamaEmbedding(model_name=config.EMBED_MODEL)
Settings.node_parser = SentenceSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)

client = chromadb.PersistentClient(path=config.DB_PATH)
try:
    client.delete_collection(config.COLLECTION)  # rebuild from scratch each run
except Exception:
    pass
collection = client.create_collection(config.COLLECTION)
store = ChromaVectorStore(chroma_collection=collection)

docs = SimpleDirectoryReader("data", recursive=True, file_metadata=file_meta).load_data()

VectorStoreIndex.from_documents(
    docs, storage_context=StorageContext.from_defaults(vector_store=store), show_progress=True
)
print(f"Indexed {len(docs)} pages into {collection.count()} chunks")
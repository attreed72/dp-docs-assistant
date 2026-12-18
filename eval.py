import csv, chromadb, config
from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from rag import product_filter

Settings.embed_model = OllamaEmbedding(model_name=config.EMBED_MODEL)
col = chromadb.PersistentClient(path=config.DB_PATH).get_collection(config.COLLECTION)
index = VectorStoreIndex.from_vector_store(ChromaVectorStore(chroma_collection=col))

rows = list(csv.DictReader(open("eval_questions.csv", encoding="utf-8")))
hits = 0
for r in rows:
    # a new retriever for each question, filtered to the product it mentions
    retriever = index.as_retriever(similarity_top_k=config.TOP_K,
                                   filters=product_filter(r["question"]))
    files = [n.node.metadata.get("file_name") for n in retriever.retrieve(r["question"])]
    ok = r["expected_file"] in files
    hits += ok
    print("HIT " if ok else "MISS", r["question"][:70], "" if ok else f"\n      got: {files}")
print(f"Hit rate {hits}/{len(rows)} = {hits/len(rows):.0%} (chunk {config.CHUNK_SIZE}, top-k {config.TOP_K})")
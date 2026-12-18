import re, time, json
import chromadb
from llama_index.core import VectorStoreIndex, Settings, PromptTemplate
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore
import config

PRODUCTS = ["avamar", "networker", "powerprotect", "cyber-recovery", "data-domain"]

QA_PROMPT = PromptTemplate(
    "Answer using ONLY the context below. If the answer is not in the context, say you don't know.\n"
    "Context:\n{context_str}\n\nQuestion: {query_str}\nAnswer:"
)

def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

def product_filter(question: str):
    q = question.lower()
    for p in PRODUCTS:
        if p.replace("-", " ") in q:
            return MetadataFilters(filters=[MetadataFilter(key="product", value=p)])
    return None

def build_engine():
    """Returns the index; a filtered query engine is made per question in ask()."""
    Settings.embed_model = OllamaEmbedding(model_name=config.EMBED_MODEL)
    Settings.llm = Ollama(model=config.LLM_MODEL, request_timeout=300)
    collection = chromadb.PersistentClient(path=config.DB_PATH).get_collection(config.COLLECTION)
    return VectorStoreIndex.from_vector_store(ChromaVectorStore(chroma_collection=collection))

def ask(index, question: str) -> dict:
    start = time.time()
    engine = index.as_query_engine(similarity_top_k=config.TOP_K, text_qa_template=QA_PROMPT,
                                   filters=product_filter(question))
    resp = engine.query(question)
    sources = [
        f"{n.node.metadata.get('file_name')} p.{n.node.metadata.get('page_label', '?')} (score {n.score:.2f})"
        for n in resp.source_nodes
    ]
    result = {"question": question, "answer": strip_think(str(resp)),
              "sources": sources, "seconds": round(time.time() - start, 1)}
    with open("queries.jsonl", "a", encoding="utf-8") as log:
        log.write(json.dumps(result) + "\n")
    return result
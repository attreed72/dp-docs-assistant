import gradio as gr
from rag import build_engine, ask

engine = build_engine()

def chat(message, history):
    r = ask(engine, message)
    return r["answer"] + "\n\n**Sources:**\n" + "\n".join("- " + s for s in r["sources"]) + f"\n\n_{r['seconds']} s_"

gr.ChatInterface(chat, title="Data Protection Docs Assistant (local DeepSeek)").launch()
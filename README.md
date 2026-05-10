# Local Streamlit RAG with Ollama

This project runs a fully local RAG app with:
- Streamlit UI
- LlamaIndex retrieval pipeline
- ChromaDB vector store
- Ollama local LLM inference
- HuggingFace local embeddings

## 1) Install Ollama

- Windows: download and install from [https://ollama.com/download](https://ollama.com/download)
- Start the Ollama server:

```powershell
ollama serve
```

## 2) Pull local LLMs

Preferred model:

```powershell
ollama pull llama3.1
```

Fallback model:

```powershell
ollama pull qwen2.5-coder
```

## 3) Python dependencies

```powershell
pip install -r requirements.txt
```

## 4) Configure environment

Edit `.env` if needed:

```env
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.1
OLLAMA_TIMEOUT_SECONDS=120
```

## 5) Run the app

```powershell
streamlit run app.py
```

## Troubleshooting

- **Ollama not running**: start with `ollama serve`
- **Model missing**: run `ollama pull llama3.1` (or fallback `ollama pull qwen2.5-coder`)
- **Timeouts on weak hardware**: increase `OLLAMA_TIMEOUT_SECONDS` in `.env`, or use `qwen2.5-coder`

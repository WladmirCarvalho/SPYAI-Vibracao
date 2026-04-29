from fastapi import FastAPI
from pydantic import BaseModel
from llama_cpp import Llama
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Configuração da API
app = FastAPI(
    title="API de Análise de Vibração com RAG",
    description="IA Especialista que consulta manuais técnicos antes de responder."
)

# 2. Carrega a Memória (Os manuais que você processou)
print("🧠 Carregando memória dos manuais...")
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory="banco_vetorial", embedding_function=embedding_model)

# 3. Carrega o Cérebro (Llama)
print("🤖 Carregando modelo Llama (Isso pode demorar um pouco)...")
llm = Llama(
    model_path="modelo.gguf",
    n_ctx=2048,
    verbose=False
)
print("✅ Sistema pronto!")

class Pergunta(BaseModel):
    texto: str

@app.post("/analisar")
def analisar_vibracao(pergunta: Pergunta):
    print(f"\n📩 Recebi a pergunta: {pergunta.texto}")
    
    # PASSO A: Buscar na memória (RAG)
    print("🔎 Consultando manuais...")
    resultados = db.similarity_search(pergunta.texto, k=3) # Pega os 3 melhores trechos
    
    # Junta os trechos encontrados em um único texto
    contexto = "\n\n".join([f"Trecho do Manual: {doc.page_content}" for doc in resultados])
    
    # PASSO B: Montar o Prompt para a IA
    prompt_final = f"""
    Você é um especialista em análise de vibração industrial.
    Use APENAS as informações do contexto abaixo para responder a pergunta do engenheiro.
    Se a resposta não estiver no contexto, diga que não encontrou no manual.

    CONTEXTO TÉCNICO:
    {contexto}

    PERGUNTA DO ENGENHEIRO: 
    {pergunta.texto}

    RESPOSTA TÉCNICA:
    """

    # PASSO C: Gerar a resposta
    print("✍️  Gerando resposta...")
    output = llm(
        prompt_final, 
        max_tokens=500, 
        temperature=0.1, # Temperatura baixa para ser mais fiel ao manual
        stop=["PERGUNTA DO ENGENHEIRO:", "CONTEXTO TÉCNICO:"]
    )
    
    resposta = output["choices"][0]["text"].strip()
    return {"resposta": resposta, "fontes_consultadas": len(resultados)}

# Para rodar: python -m uvicorn api_vibracao:app --reload
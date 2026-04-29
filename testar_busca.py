from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

PASTA_MEMORIA = "banco_vetorial"

def buscar_info(pergunta):
    print(f"\n🔎 PERGUNTA: '{pergunta}'")
    print("..." * 10)
    
    # Carrega a memória
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = Chroma(persist_directory=PASTA_MEMORIA, embedding_function=embedding_model)

    # Busca os 3 trechos mais relevantes do PDF
    resultados = db.similarity_search(pergunta, k=3)

    for i, doc in enumerate(resultados):
        print(f"📄 TRECHO {i+1} (Página {doc.metadata.get('page', '?')} do PDF):")
        print(f"Texto: \"{doc.page_content[:400]}...\"") # Mostra os primeiros 400 caracteres
        print("-" * 30)

if __name__ == "__main__":
    # Teste 1: Sobre equipamentos citados no PDF
    buscar_info("O que é o VIBXPERT II?")
    
    # Teste 2: Sobre conceitos técnicos do PDF
    buscar_info("Como identificar folga mecânica no espectro?")
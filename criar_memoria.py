import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter # <--- Mudou aqui
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Configurações
PASTA_PDFS = "manuais"
PASTA_MEMORIA = "banco_vetorial"

def criar_base_conhecimento():
    print(f"🚀 Procurando PDFs na pasta '{PASTA_PDFS}'...")
    
    # Verifica se a pasta existe
    if not os.path.exists(PASTA_PDFS):
        os.makedirs(PASTA_PDFS)
        print(f"⚠️ A pasta '{PASTA_PDFS}' não existia e foi criada. Coloque seus PDFs lá!")
        return

    arquivos = [f for f in os.listdir(PASTA_PDFS) if f.endswith('.pdf')]
    if not arquivos:
        print("❌ Erro: Nenhum PDF encontrado! Coloque o arquivo PDF dentro da pasta 'manuais'.")
        return

    documentos_totais = []
    # 2. Lê cada PDF
    for arquivo in arquivos:
        caminho = os.path.join(PASTA_PDFS, arquivo)
        print(f"📖 Lendo arquivo: {arquivo}...")
        try:
            loader = PyPDFLoader(caminho)
            docs = loader.load()
            documentos_totais.extend(docs)
        except Exception as e:
            print(f"❌ Erro ao ler {arquivo}: {e}")

    if not documentos_totais:
        print("❌ Nenhum documento foi lido com sucesso.")
        return

    # 3. Quebra o texto
    print(f"✂️  Dividindo {len(documentos_totais)} páginas em trechos menores...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    textos_divididos = text_splitter.split_documents(documentos_totais)

    # 4. Cria a memória
    print("💾 Criando 'cérebro' da IA (Embeddings)... Aguarde.")
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Limpa banco antigo se existir para evitar duplicidade
    if os.path.exists(PASTA_MEMORIA):
        import shutil
        try:
            shutil.rmtree(PASTA_MEMORIA)
            print("🧹 Memória antiga limpa.")
        except:
            pass
        
    db = Chroma.from_documents(
        documents=textos_divididos,
        embedding=embedding_model,
        persist_directory=PASTA_MEMORIA
    )
    print(f"✅ Sucesso! Memória criada na pasta '{PASTA_MEMORIA}'.")

if __name__ == "__main__":
    criar_base_conhecimento()
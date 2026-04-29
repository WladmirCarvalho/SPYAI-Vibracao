# SPYAI - Monitoramento de Vibração com LLM Local

Este projeto utiliza Inteligência Artificial (LLMs) para analisar dados de vibração e manuais técnicos de máquinas industriais. O sistema utiliza a técnica de **RAG (Retrieval-Augmented Generation)** para buscar informações específicas em manuais técnicos e fornecer diagnósticos baseados em conhecimento especializado.

## 🚀 Funcionalidades
- **Análise de Vibração:** Interface para diagnóstico de falhas em máquinas.
- **Base de Conhecimento:** Banco vetorial (ChromaDB) com manuais técnicos processados.
- **LLM Local:** Execução de modelos quantizados (GGUF) via `llama-cpp-python` para garantir privacidade dos dados e execução offline.
- **API em Flask:** Backend estruturado para comunicação entre o motor de IA e a interface do usuário.

## 🛠️ Tecnologias Utilizadas
- **Linguagem:** Python 3.12
- **IA/LLM:** Llama-cpp-python
- **Orquestração RAG:** LangChain
- **Banco de Dados Vetorial:** ChromaDB
- **Backend:** Flask / Flask-CORS
- **Processamento de Documentos:** PyPDF

## 📋 Como Executar
1. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt

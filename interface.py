import streamlit as st
from llama_cpp import Llama

# 1. Configuração da Página
st.set_page_config(page_title="IA de Vibração", page_icon="⚙️")
st.title("⚙️ Assistente Técnico de Vibração")

# 2. Carregamento do Modelo (Com Cache para não travar)
# O @st.cache_resource faz o modelo carregar só uma vez e ficar na memória
@st.cache_resource
def carregar_modelo():
    print("Carregando modelo na memória...")
    return Llama(
        model_path="modelo.gguf", 
        n_ctx=2048, 
        verbose=False
    )

# Tenta carregar. Se não achar o arquivo, avisa o usuário.
try:
    llm = carregar_modelo()
except Exception as e:
    st.error(f"Erro ao carregar o modelo! Verifique se o arquivo 'modelo.gguf' está na pasta. Detalhe: {e}")
    st.stop()

# 3. Gerenciamento do Chat (Histórico)
if "mensagens" not in st.session_state:
    st.session_state.mensagens = []

# Mostra as mensagens antigas na tela
for msg in st.session_state.mensagens:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 4. Campo de Pergunta (Onde a mágica acontece)
prompt_usuario = st.chat_input("Descreva o problema de vibração aqui...")

if prompt_usuario:
    # Mostra a pergunta do usuário na tela
    st.chat_message("user").markdown(prompt_usuario)
    st.session_state.mensagens.append({"role": "user", "content": prompt_usuario})

    # Cria o espaço onde a resposta vai aparecer
    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("🤖 *Analisando dados...*")
        
        # Formata o prompt técnico
        prompt_formatado = f"""<|start_header_id|>system<|end_header_id|>
        Você é um especialista em análise de vibração nível 4. Responda em Português do Brasil.
        Seja técnico, direto e cite normas quando aplicável.<|eot_id|>
        <|start_header_id|>user<|end_header_id|>
        {prompt_usuario}<|eot_id|>
        <|start_header_id|>assistant<|end_header_id|>
        """

        # Gera a resposta
        output = llm(
            prompt_formatado,
            max_tokens=1024,
            stop=["<|eot_id|>"],
            echo=False
        )
        
        resposta_final = output['choices'][0]['text']
        
        # Mostra a resposta final
        placeholder.markdown(resposta_final)
    
    # Salva no histórico
    st.session_state.mensagens.append({"role": "assistant", "content": resposta_final})
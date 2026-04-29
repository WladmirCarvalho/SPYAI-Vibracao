from llama_cpp import Llama

# 1. Carrega a IA (o arquivo modelo.gguf que está na pasta)
print("⚙️ Carregando o cérebro da IA... (aguarde...)")
llm = Llama(
    model_path="modelo.gguf",
    n_ctx=2048,        # Memória de contexto
    verbose=False      # Não mostrar logs técnicos
)

# 2. A NOVA PERGUNTA TÉCNICA
pergunta = "Cite quais são os parâmetros para detecção de defeitos no aro exterior do rolamento"

print(f"\n🗣️ Pergunta: {pergunta}")
print("🤖 A IA está analisando os dados...\n")

# 3. Monta o Prompt (formato Llama 3)
prompt = f"""<|start_header_id|>system<|end_header_id|>
Você é um Engenheiro de Vibração Sênior. Responda de forma técnica, citando frequências se necessário.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
{pergunta}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
"""

# 4. Gera a resposta
output = llm(
    prompt,
    max_tokens=500,    # Aumentei um pouco para a resposta caber
    stop=["<|eot_id|>"],
    echo=False
)

# 5. Mostra o resultado final
print("-" * 50)
print(output['choices'][0]['text'])
print("-" * 50)
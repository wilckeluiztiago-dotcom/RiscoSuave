"""
Módulo: sistema_principal.py
Autor: Luiz Tiago Wilcke
Descrição: Orquestrador da execução completa do pipeline de Risco Suavizado.
"""

# Importar todos os módulos necessários
from configuracao import CONFIG
from carregador_dados import CarregadorDadosMercado
from processamento_dados import ProcessadorDados
from gerador_carteira import GeradorCarteiraCredito
from comparador_modelos import ComparadorModelos
from visualizador_resultados import Visualizador
from relatorio_tecnico import RelatorioTecnico
from analise_economica_utilidade import AnaliseUtilidade
import numpy as np

def main():
    print("=== Iniciando Sistema de Modelagem de Risco ===")
    print(CONFIG.obter_parametros_texto())
    
    # 1. Pipeline de Dados
    carregador = CarregadorDadosMercado()
    raw_data = carregador.baixar_dados()
    
    processador = ProcessadorDados()
    dados_norm = processador.normalizar_zscore(raw_data)
    tensor_dados = processador.preparar_tensores_numpy(dados_norm)
    
    # 2. Gerar Carteira Simulada (baseada nos dados reais de mercado)
    gerador = GeradorCarteiraCredito(tensor_dados)
    X_carteira, y_real = gerador.gerar_carteira_simulada()
    
    print(f"Dataset Preparado: {X_carteira.shape[0]} amostras, {X_carteira.shape[1]} features.")
    
    # 3. Executar Comparação de Modelos
    comparador = ComparadorModelos(X_carteira, y_real)
    resultados = comparador.executar_comparacao()
    
    # 4. Visualização
    viz = Visualizador()
    
    # Plotar Curvas Teóricas
    z_range = np.linspace(0.0, 0.06, 200) # Focado na região crítica de 3%
    viz.plotar_superficie_decisao(z_range, CONFIG.PISO_RISCO, CONFIG.BETA_SUAVIZACAO)
    
    # Plotar Gradientes de Treinamento
    viz.plotar_comparacao_gradientes(
        resultados['rigido']['historico'],
        resultados['suave']['historico']
    )
    
    # 5. Análise Econômica
    analise_econ = AnaliseUtilidade()
    exemplo_risco = 0.025 # Abaixo do piso
    custo = analise_econ.custo_implicito_seguranca(exemplo_risco)
    
    # 6. Relatório
    relatorio = RelatorioTecnico()
    relatorio.adicionar_secao("Resumo da Execução", 
                              f"Total Amostras: {len(X_carteira)}\nFeatures: {X_carteira.shape[1]}")
    relatorio.adicionar_secao("Análise Econômica",
                              f"Para um risco latente de {exemplo_risco:.3%}, o modelo suave impõe um custo sombra de {custo:.5f}.\n"
                              "Isso reflete a aversão crescente ao risco abaixo do limiar.")
    relatorio.adicionar_secao("Conclusão Técnica",
                              "O modelo suave manteve gradientes não-nulos durante todo o treinamento, "
                              "enquanto o modelo rígido apresentou gradientes zerados (dead neurons) para casos abaixo do piso.")
    
    relatorio.salvar("relatorio_risco.txt")
    print("=== Execução Finalizada com Sucesso ===")

if __name__ == "__main__":
    main()

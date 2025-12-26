"""
Módulo: gerador_carteira.py
Autor: Luiz Tiago Wilcke
Descrição: Simula uma carteira de crédito (FIDC) associada aos dados de mercado.
Nós geramos um 'risco latente real' desconhecido que depende linearmente
dos dados de mercado, mais um ruído.
"""

import numpy as np
from configuracao import CONFIG

class GeradorCarteiraCredito:
    def __init__(self, dados_mercado_normalizados):
        self.dados_mercado = dados_mercado_normalizados
        self.n_amostras = CONFIG.OBSERVACOES_CARTEIRA
        
    def gerar_carteira_simulada(self):
        """
        Gera uma carteira sintética onde o risco latente (z) é função 
        dos indicadores de mercado reais + características idiossincráticas.
        """
        n_features = self.dados_mercado.shape[1]
        
        # Pesos "Reais" desconhecidos que o modelo tentará aprender
        # Assumimos que o mercado afeta o risco de crédito
        pesos_reais = np.random.uniform(-0.05, 0.05, size=(n_features, 1))
        bias_real = 0.02 # Um risco base de 2% (antes do piso)
        
        # Amostrar dias aleatórios dos dados de mercado para criar "clientes"
        # Cada cliente entra na carteira em um dia específico com aquelas condições de mercado
        indices_aleatorios = np.random.randint(0, self.dados_mercado.shape[0], self.n_amostras)
        features_carteira = self.dados_mercado[indices_aleatorios]
        
        # Calcular Risco Latente Teórico (sem piso)
        risco_latente = np.dot(features_carteira, pesos_reais) + bias_real
        
        # Adicionar ruído idiossincrático (específico da empresa/cliente)
        ruido = np.random.normal(0, 0.01, size=(self.n_amostras, 1))
        risco_latente_final = risco_latente + ruido
        
        # IMPORTANTE: O "alvo" observado (Y) no mundo real respeitaria uma lógica complexa.
        # Aqui vamos simular que observamos a inadimplência REALizada.
        # No artigo, o autor fala sobre ordenar risco.
        # Vamos assumir que queremos prever esse 'risco_latente_final'.
        
        return features_carteira, risco_latente_final

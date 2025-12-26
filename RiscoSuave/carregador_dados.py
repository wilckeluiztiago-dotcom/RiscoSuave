"""
Módulo: carregador_dados.py
Autor: Luiz Tiago Wilcke
Descrição: Responsável por baixar dados reais do mercado financeiro via yfinance
para servirem como variáveis explicativas (features) do modelo de risco.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from configuracao import CONFIG

class CarregadorDadosMercado:
    def __init__(self):
        self.tickers = CONFIG.TICKERS_MERCADO
        self.periodo = CONFIG.PERIODO_DADOS
        
    def baixar_dados(self):
        """
        Baixa os dados históricos de fechamento ajustado.
        Retorna um DataFrame com os retornos diários logarítmicos.
        """
        print(f"Baixando dados reais para: {self.tickers}...")
        try:
            dados = yf.download(
                self.tickers, 
                period=self.periodo, 
                interval=CONFIG.INTERVALO_DADOS, 
                progress=False
            )['Adj Close']
            
            # Tratar dados faltantes
            dados = dados.ffill().bfill().dropna()
            
            if dados.empty:
                raise ValueError("Nenhum dado foi baixado. Verifique sua conexão.")
                
            # Calcular retornos logarítmicos para normalização natural
            retornos = np.log(dados / dados.shift(1)).dropna()
            
            print(f"Dados baixados com sucesso: {retornos.shape[0]} dias de negociação.")
            return retornos
            
        except Exception as e:
            print(f"Erro ao baixar dados: {str(e)}")
            # Fallback para dados sintéticos se falhar (para garantir execução offline se necessário)
            print("Gerando dados sintéticos de fallback...")
            return self._gerar_dados_sinteticos()

    def _gerar_dados_sinteticos(self):
        """Gera dados aleatórios se a conexão falhar."""
        dias = 500
        n_ativos = len(self.tickers)
        dados = np.random.normal(0, 0.01, (dias, n_ativos))
        return pd.DataFrame(dados, columns=self.tickers)

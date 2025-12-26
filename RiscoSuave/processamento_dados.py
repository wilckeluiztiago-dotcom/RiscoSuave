"""
Módulo: processamento_dados.py
Autor: Luiz Tiago Wilcke
Descrição: Realiza a limpeza e normalização (Z-Score) dos dados.
A normalização é crucial para o bom comportamento do gradiente descendente.
"""

import pandas as pd
import numpy as np

class ProcessadorDados:
    def __init__(self):
        self.media = None
        self.desvio_padrao = None
        
    def normalizar_zscore(self, dataframe):
        """
        Aplica normalização Z-Score: (x - media) / desvio.
        Armazena estatísticas para desnormalização futura se necessário.
        """
        self.media = dataframe.mean()
        self.desvio_padrao = dataframe.std()
        
        # Evitar divisão por zero
        self.desvio_padrao[self.desvio_padrao == 0] = 1.0
        
        dados_normalizados = (dataframe - self.media) / self.desvio_padrao
        return dados_normalizados
    
    def preparar_tensores_numpy(self, dataframe):
        """Converte DataFrame pandas para arrays numpy float32."""
        return dataframe.values.astype(np.float32)

    def obter_estatisticas(self):
        return {
            "media": self.media,
            "desvio": self.desvio_padrao
        }

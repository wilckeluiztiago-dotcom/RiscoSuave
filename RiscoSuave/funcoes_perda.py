"""
Módulo: funcoes_perda.py
Autor: Luiz Tiago Wilcke
Descrição: Define a função de custo a ser minimizada.
Usaremos Erro Quadrático Médio (MSE), mas aplicado à saída transformada.
"""

import numpy as np

class FuncoesPerda:
    
    @staticmethod
    def mse(y_pred, y_true):
        """Mean Squared Error."""
        return np.mean((y_pred - y_true) ** 2)
    
    @staticmethod
    def derivada_mse(y_pred, y_true):
        """
        Derivada do MSE em relação à predição (dLoss/dY_pred).
        """
        n = len(y_true)
        return 2 * (y_pred - y_true) / n

"""
Módulo: matematica_base_operacoes.py
Autor: Luiz Tiago Wilcke
Descrição: Funções de baixo nível para operações vetoriais seguras e
tratamento de estabilidade numérica.
"""

import numpy as np

def sigmoide(x):
    """
    Função Sigmoide logisticamente estável.
    1 / (1 + exp(-x))
    """
    # Previne overflow para valores muito negativos de x ao usar exp(-x)
    return np.where(x >= 0, 
                    1 / (1 + np.exp(-x)), 
                    np.exp(x) / (1 + np.exp(x)))

def recorte_seguro(x, min_val=-100, max_val=100):
    """Recorta valores para evitar overflows em exp()."""
    return np.clip(x, min_val, max_val)

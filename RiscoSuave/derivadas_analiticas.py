"""
Módulo: derivadas_analiticas.py
Autor: Luiz Tiago Wilcke
Descrição: Calcula as derivadas (gradientes) das funções de ativação.
Essencial para demonstrar o problema do "gradiente morto".
"""

import numpy as np
from matematica_base_operacoes import sigmoide
from configuracao import CONFIG

class Derivadas:
    
    @staticmethod
    def gradiente_piso_rigido(z, tau=None):
        """
        Derivada de max(tau, z).
        É 0 se z < tau, e 1 se z > tau.
        Indefinida em z = tau (assumimos 0 ou 1, aqui 1).
        """
        if tau is None: tau = CONFIG.PISO_RISCO
        # Retorna 1.0 onde z >= tau, e 0.0 onde z < tau
        grad = np.where(z >= tau, 1.0, 0.0)
        return grad
    
    @staticmethod
    def gradiente_piso_suave(z, tau=None, beta=None):
        """
        Derivada da Softplus deslocada.
        f'(z) = Sigmoid(beta * (z - tau)).
        Nunca é zero! Gradiente sempre flui.
        """
        if tau is None: tau = CONFIG.PISO_RISCO
        if beta is None: beta = CONFIG.BETA_SUAVIZACAO
        
        argumento = beta * (z - tau)
        return sigmoide(argumento)

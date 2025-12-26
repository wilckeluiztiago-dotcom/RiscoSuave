"""
Módulo: funcoes_ativacao.py
Autor: Luiz Tiago Wilcke
Descrição: Implementa as funções de "piso" de risco: 
Hard Floor (Máximo) e Soft Floor (Softplus Deslocada).
Contém a lógica principal do artigo.
"""

import numpy as np
from configuracao import CONFIG

class FuncoesAtivacao:
    
    @staticmethod
    def piso_rigido(z, tau=None):
        """
        Abordagem ingênua: max(tau, z).
        Causa gradiente morto quando z < tau.
        """
        if tau is None:
            tau = CONFIG.PISO_RISCO
        return np.maximum(tau, z)
    
    @staticmethod
    def piso_suave(z, tau=None, beta=None):
        """
        Abordagem suave robusta: tau + (1/beta) * Softplus(beta * (z - tau)).
        Implementação numericamente estável para evitar overflow da exponencial.
        
        Args:
            z: Risco latente (array numpy).
            tau: Valor do piso (ex: 0.03).
            beta: Parâmetro de nitidez (ex: 10.0).
        """
        if tau is None: tau = CONFIG.PISO_RISCO
        if beta is None: beta = CONFIG.BETA_SUAVIZACAO
        
        x = beta * (z - tau)
        
        # Identidade de estabilidade numérica do artigo:
        # Para x grande (> 20), Softplus(x) ≈ x
        # Isso evita calcular exp(300) que daria overflow.
        parte_suave = np.where(x > 20, x, np.log1p(np.exp(x)))
        
        return tau + parte_suave / beta

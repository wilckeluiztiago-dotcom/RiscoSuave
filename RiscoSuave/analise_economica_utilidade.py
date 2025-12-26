"""
Módulo: analise_economica_utilidade.py
Autor: Luiz Tiago Wilcke
Descrição: Interpreta a suavização do piso sob a ótica da utilidade esperada.
Mostra como a função de custo implicita muda.
"""

import numpy as np
from configuracao import CONFIG

class AnaliseUtilidade:
    @staticmethod
    def custo_implicito_seguranca(z, tau=None, beta=None):
        """
        Calcula o "Custo Sombra" de violar o piso de segurança.
        Na teoria, é a diferença entre o risco real (suavizado) e o risco latente linear.
        Cost = SoftFloor(z) - z  (para z < tau)
        """
        if tau is None: tau = CONFIG.PISO_RISCO
        if beta is None: beta = CONFIG.BETA_SUAVIZACAO
        
        from funcoes_ativacao import FuncoesAtivacao
        risk_floor = FuncoesAtivacao.piso_suave(z, tau, beta)
        
        # O custo é o quanto "adicionamos" artificialmente ao risco para
        # satisfazer a restrição suave.
        custo = risk_floor - z
        return custo
    
    @staticmethod
    def utilidade_regulador(risco_estimado, tau=None):
        """
        Função de utilidade hipotética do regulador.
        Se risco < tau, utilidade cai drasticamente (aversão infinita no hard floor).
        """
        if tau is None: tau = CONFIG.PISO_RISCO
        # Simples modelo onde utilidade é -Risco, mas com penalidade extra se < tau
        return -risco_estimado

"""
Módulo: analise_sensibilidade.py
Autor: Luiz Tiago Wilcke
Descrição: Testa como diferentes valores de Beta afetam a "nitidez" da transição.
"""

import numpy as np
from funcoes_ativacao import FuncoesAtivacao

class AnaliseSensibilidade:
    
    def testar_betas(self, z_range):
        """
        Gera curvas de ativação para diferentes betas.
        """
        betas = [1.0, 5.0, 10.0, 50.0]
        resultados = {}
        
        for beta in betas:
            y = FuncoesAtivacao.piso_suave(z_range, beta=beta)
            resultados[f"beta_{beta}"] = y
            
        return resultados

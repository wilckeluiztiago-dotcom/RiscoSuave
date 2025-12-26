"""
Módulo: visualizador_resultados.py
Autor: Luiz Tiago Wilcke
Descrição: Gera gráficos de alta qualidade para o relatório.
"""

import matplotlib.pyplot as plt
import numpy as np
import os
from configuracao import CONFIG

class Visualizador:
    def __init__(self):
        plt.style.use('seaborn-v0_8-darkgrid')
        self.output_dir = 'resultados_graficos'
        os.makedirs(self.output_dir, exist_ok=True)
        
    def plotar_comparacao_gradientes(self, hist_rigido, hist_suave):
        """Plot da evolução da norma do gradiente durante o treino."""
        plt.figure(figsize=(10, 6))
        plt.plot(hist_rigido['grad_norm'], label='Gradiente (Rígido)', color=CONFIG.COR_MODELO_RIGIDO, linestyle='--')
        plt.plot(hist_suave['grad_norm'], label='Gradiente (Suave)', color=CONFIG.COR_MODELO_SUAVE)
        
        plt.title('Problema do Gradiente Morto: Rígido vs Suave')
        plt.xlabel('Época')
        plt.ylabel('Norma Média do Gradiente')
        plt.legend()
        plt.savefig(f"{self.output_dir}/gradientes.png")
        plt.close()
        print("Gráfico de gradientes salvo.")

    def plotar_superficie_decisao(self, z_range, tau, beta):
        """Plot das funções de ativação teóricas."""
        from funcoes_ativacao import FuncoesAtivacao
        
        y_rigido = FuncoesAtivacao.piso_rigido(z_range, tau)
        y_suave = FuncoesAtivacao.piso_suave(z_range, tau, beta)
        
        plt.figure(figsize=(10, 6))
        plt.plot(z_range, y_rigido, label='Piso Rígido (Max)', color=CONFIG.COR_MODELO_RIGIDO, linewidth=2)
        plt.plot(z_range, y_suave, label=f'Piso Suave (Beta={beta})', color=CONFIG.COR_MODELO_SUAVE, linewidth=2)
        
        plt.axhline(tau, color='gray', linestyle=':', label='Piso (Tau)')
        plt.title('Funções de Ativação de Risco')
        plt.xlabel('Risco Latente (z)')
        plt.ylabel('Risco Observado (y)')
        plt.legend()
        plt.savefig(f"{self.output_dir}/funcoes_ativacao.png")
        plt.close()
        print("Gráfico de funções salvo.")

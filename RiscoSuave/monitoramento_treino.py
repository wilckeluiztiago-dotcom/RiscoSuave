"""
Módulo: monitoramento_treino.py
Autor: Luiz Tiago Wilcke
Descrição: Registra histórico de Loss e Gradientes para plotagem posterior.
"""

class MonitorTreino:
    def __init__(self):
        self.historico_loss = []
        self.historico_gradiente_norma = []
        
    def registrar(self, loss, gradiente):
        import numpy as np
        self.historico_loss.append(loss)
        # Calcula a norma L2 média do gradiente que chegou ao modelo linear
        norma = np.mean(np.abs(gradiente))
        self.historico_gradiente_norma.append(norma)
        
    def obter_historico(self):
        return {
            "loss": self.historico_loss,
            "grad_norm": self.historico_gradiente_norma
        }

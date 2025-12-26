"""
Módulo: otimizador_gradiente.py
Autor: Luiz Tiago Wilcke
Descrição: Loop de treinamento manual para ter controle total sobre o processo
de retropropagação e facilitar a demonstração didática.
"""

from funcoes_perda import FuncoesPerda
from monitoramento_treino import MonitorTreino
from configuracao import CONFIG

class TreinadorModelo:
    def __init__(self, modelo, lr=None, epocas=None):
        self.modelo = modelo
        self.lr = lr if lr else CONFIG.TAXA_APRENDIZADO
        self.epocas = epocas if epocas else CONFIG.EPOCAS
        self.monitor = MonitorTreino()
        
    def treinar(self, x_treino, y_treino):
        print(f"Iniciando treinamento por {self.epocas} épocas...")
        
        for epoca in range(self.epocas):
            # 1. Forward Pass
            y_pred = self.modelo.forward(x_treino)
            
            # 2. Calcular Loss
            loss = FuncoesPerda.mse(y_pred, y_treino)
            
            # 3. Calcular Gradiente da Loss (dL/dY_pred)
            grad_loss = FuncoesPerda.derivada_mse(y_pred, y_treino)
            
            # 4. Backward Pass (Propagar gradiente pelo modelo)
            # Retorna o gradiente que chegou na camada linear (após passar pela ativação)
            grad_propagado = self.modelo.backward(grad_loss)
            
            # 5. Atualizar Pesos
            self.modelo.atualizar_parametros(self.lr)
            
            # 6. Registrar métricas
            self.monitor.registrar(loss, grad_propagado)
            
            if epoca % 10 == 0:
                print(f"Época {epoca}: Loss = {loss:.6f}")
                
        print("Treinamento concluído.")
        return self.monitor.obter_historico()

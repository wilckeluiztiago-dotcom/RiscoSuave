"""
Módulo: modelo_linear_latente.py
Autor: Luiz Tiago Wilcke
Descrição: Implementa a regressão linear base que estima o "score de risco latente" (z).
Este é o núcleo aprendível antes da aplicação do piso.
"""

import numpy as np

class ModeloLinearLatente:
    def __init__(self, n_features):
        # Inicialização Xavier/Glorot para pesos
        self.W = np.random.randn(n_features, 1) * np.sqrt(1 / n_features)
        self.b = np.zeros((1, 1))
        
        # Armazenar entrada para o backward pass
        self.x_cache = None
        
        # Gradientes
        self.dW = None
        self.db = None
        
    def forward(self, x):
        """Calcula z = xW + b."""
        self.x_cache = x
        z = np.dot(x, self.W) + self.b
        return z
    
    def backward(self, dL_dz):
        """
        Recebe o gradiente vindo da função de ativação (dL/dz)
        e calcula os gradientes para os pesos (dL/dW, dL/db).
        
        dL/dW = x.T * dL/dz
        dL/db = sum(dL/dz)
        """
        batch_size = self.x_cache.shape[0]
        self.dW = np.dot(self.x_cache.T, dL_dz) / batch_size
        self.db = np.sum(dL_dz, axis=0, keepdims=True) / batch_size
        
        # Como é a primeira camada, não precisamos retornar dx
        return None 
    
    def atualizar(self, lr):
        self.W -= lr * self.dW
        self.b -= lr * self.db

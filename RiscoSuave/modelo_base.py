"""
Módulo: modelo_base.py
Autor: Luiz Tiago Wilcke
Descrição: Interface abstrata para garantir consistência entre os modelos.
"""

from abc import ABC, abstractmethod

class ModeloRiscoBase(ABC):
    
    @abstractmethod
    def forward(self, x):
        """Passagem direta (previsão)."""
        pass
    
    @abstractmethod
    def backward(self, grad_output):
        """Passagem reversa (cálculo de gradientes)."""
        pass
    
    @abstractmethod
    def obter_parametros(self):
        """Retorna parâmetros treináveis."""
        pass
    
    @abstractmethod
    def atualizar_parametros(self, learning_rate):
        """Atualiza pesos."""
        pass

"""
Módulo: modelo_piso_suave.py
Autor: Luiz Tiago Wilcke
Descrição: Modelo completo usando o Piso Suave (Softplus Shifted).
Permite que o gradiente flua mesmo abaixo do piso.
"""

from modelo_base import ModeloRiscoBase
from modelo_linear_latente import ModeloLinearLatente
from funcoes_ativacao import FuncoesAtivacao
from derivadas_analiticas import Derivadas
from configuracao import CONFIG

class ModeloRiscoSuave(ModeloRiscoBase):
    def __init__(self, n_features, tau=None, beta=None):
        self.linear = ModeloLinearLatente(n_features)
        self.tau = tau if tau else CONFIG.PISO_RISCO
        self.beta = beta if beta else CONFIG.BETA_SUAVIZACAO
        self.z_cache = None
        
    def forward(self, x):
        z = self.linear.forward(x)
        self.z_cache = z
        y_pred = FuncoesAtivacao.piso_suave(z, self.tau, self.beta)
        return y_pred
    
    def backward(self, grad_output):
        """
        Backpropagation através do Softplus Shifted.
        grad_local = Sigmoid(beta*(z-tau)) (Sempre > 0)
        """
        grad_ativacao = Derivadas.gradiente_piso_suave(self.z_cache, self.tau, self.beta)
        grad_para_linear = grad_output * grad_ativacao
        
        self.linear.backward(grad_para_linear)
        
        return grad_para_linear
        
    def obter_parametros(self):
        return self.linear.W, self.linear.b
    
    def atualizar_parametros(self, lr):
        self.linear.atualizar(lr)

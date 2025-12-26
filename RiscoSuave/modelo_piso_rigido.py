"""
Módulo: modelo_piso_rigido.py
Autor: Luiz Tiago Wilcke
Descrição: Modelo completo usando o Piso Rígido.
Combina o modelo linear latente com a função max(tau, z).
"""

from modelo_base import ModeloRiscoBase
from modelo_linear_latente import ModeloLinearLatente
from funcoes_ativacao import FuncoesAtivacao
from derivadas_analiticas import Derivadas
from configuracao import CONFIG

class ModeloRiscoRigido(ModeloRiscoBase):
    def __init__(self, n_features, tau=None):
        self.linear = ModeloLinearLatente(n_features)
        self.tau = tau if tau else CONFIG.PISO_RISCO
        self.z_cache = None
        
    def forward(self, x):
        z = self.linear.forward(x)
        self.z_cache = z
        y_pred = FuncoesAtivacao.piso_rigido(z, self.tau)
        return y_pred
    
    def backward(self, grad_output):
        """
        Backpropagation através do Max.
        grad_local = d(Max)/dz (que é 0 ou 1)
        grad_entrada_linear = grad_output * grad_local
        """
        grad_ativacao = Derivadas.gradiente_piso_rigido(self.z_cache, self.tau)
        grad_para_linear = grad_output * grad_ativacao
        
        self.linear.backward(grad_para_linear)
        
        # Para análise: retornamos a magnitude média do gradiente nesta etapa
        return grad_para_linear
    
    def obter_parametros(self):
        return self.linear.W, self.linear.b
    
    def atualizar_parametros(self, lr):
        self.linear.atualizar(lr)

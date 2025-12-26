"""
Módulo: comparador_modelos.py
Autor: Luiz Tiago Wilcke
Descrição: Executa o treinamento lado a lado dos dois modelos e compara métricas.
"""

import numpy as np
from otimizador_gradiente import TreinadorModelo
from modelo_piso_rigido import ModeloRiscoRigido
from modelo_piso_suave import ModeloRiscoSuave

class ComparadorModelos:
    def __init__(self, x_treino, y_treino):
        self.x = x_treino
        self.y = y_treino
        self.n_features = x_treino.shape[1]
        
        self.resultados = {}
        
    def executar_comparacao(self):
        print("\n--- Iniciando Comparação: Rígido vs Suave ---")
        
        # 1. Modelo Rígido
        print("\nTreinando Modelo Rígido (Hard Floor)...")
        modelo_rigido = ModeloRiscoRigido(self.n_features)
        treinador_rigido = TreinadorModelo(modelo_rigido)
        hist_rigido = treinador_rigido.treinar(self.x, self.y)
        
        # 2. Modelo Suave
        print("\nTreinando Modelo Suave (Soft Floor)...")
        modelo_suave = ModeloRiscoSuave(self.n_features)
        # Importante: Inicializar com mesmos pesos para comparação justa?
        # Idealmente sim, mas para simplicidade vamos deixar aleatório (seed fixa resolve globalmente)
        treinador_suave = TreinadorModelo(modelo_suave)
        hist_suave = treinador_suave.treinar(self.x, self.y)
        
        self.resultados = {
            "rigido": {
                "historico": hist_rigido,
                "modelo": modelo_rigido,
                "preds": modelo_rigido.forward(self.x)
            },
            "suave": {
                "historico": hist_suave,
                "modelo": modelo_suave,
                "preds": modelo_suave.forward(self.x)
            }
        }
        return self.resultados

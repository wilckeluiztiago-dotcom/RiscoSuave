"""
Módulo: configuracao.py
Autor: Luiz Tiago Wilcke
Descrição: Define os parâmetros globais e hiperparâmetros do modelo de risco suavizado.
"""

class ConfiguracaoGlobal:
    def __init__(self):
        # Parâmetros do Artigo
        self.PISO_RISCO = 0.03       # Tau (τ): 3% de inadimplência mínima arbitrária
        self.BETA_SUAVIZACAO = 10.0  # Beta (β): Parâmetro de temperatura entre 5 e 20
        
        # Parâmetros de Dados
        self.TICKERS_MERCADO = [
            '^BVSP',   # Ibovespa (Proxy de Risco de Mercado Local)
            'BRL=X',   # USD/BRL (Risco Cambial)
            '^TNX',    # Treasury Yield 10 Years (Risco Global)
            'ITUB4.SA' # Proxy setor financeiro
        ]
        self.PERIODO_DADOS = '2y'
        self.INTERVALO_DADOS = '1d'
        
        # Hiperparâmetros de Treinamento
        self.TAXA_APRENDIZADO = 0.01
        self.EPOCAS = 100
        self.SEMENTE_ALEATORIA = 42
        self.OBSERVACOES_CARTEIRA = 1000 # Número de "créditos" na carteira simulada
        
        # Configurações de Visualização
        self.COR_MODELO_RIGIDO = 'red'
        self.COR_MODELO_SUAVE = 'blue'
        
    def obter_parametros_texto(self):
        """Retorna uma string descritiva da configuração atual."""
        return (f"Configuração:\n"
                f"  Tau (Piso): {self.PISO_RISCO:.2%}\n"
                f"  Beta (Suavização): {self.BETA_SUAVIZACAO}\n"
                f"  Ativos: {', '.join(self.TICKERS_MERCADO)}")

# Instância global para ser importada
CONFIG = ConfiguracaoGlobal()

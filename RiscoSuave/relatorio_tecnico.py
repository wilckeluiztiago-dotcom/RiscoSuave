"""
Módulo: relatorio_tecnico.py
Autor: Luiz Tiago Wilcke
Descrição: Consolida os resultados em um relatório legível.
"""

class RelatorioTecnico:
    def __init__(self):
        self.linhas = []
        
    def adicionar_secao(self, titulo, conteudo):
        self.linhas.append(f"\n## {titulo}\n")
        self.linhas.append(conteudo)
        
    def salvar(self, caminho="relatorio_final.txt"):
        with open(caminho, "w") as f:
            f.write("\n".join(self.linhas))
        print(f"Relatório salvo em: {caminho}")

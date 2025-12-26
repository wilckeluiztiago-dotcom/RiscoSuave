# Modelo de Risco com Threshold Suavizado (PyRisk)

**Autor**: Luiz Tiago Wilcke  
**Versão**: 1.0.0

## Visão Geral
Este projeto implementa uma abordagem avançada de modelagem de risco financeiro (FIDC/Crédito) utilizando **Funções de Ativação Suaves (Shifted Softplus)** para impor pisos regulatórios de risco (ex: 3%) sem causar problemas de "Gradiente Morto" em redes neurais e modelos de otimização.

O sistema é composto por **20 módulos Python** independentes e utiliza **dados reais de mercado** (Ibovespa, Dólar, Juros) via `yfinance` para simular fatores macroeconômicos de risco.

## Estrutura do Projeto
O código é modular e segue princípios de Clean Architecture:

1.  **Configuração e Dados**: `carregador_dados.py`, `configuracao.py`...
2.  **Matemática Core**: `funcoes_ativacao.py`, `derivadas_analiticas.py`...
3.  **Modelagem**: `modelo_piso_suave.py`, `modelo_piso_rigido.py`...
4.  **Análise**: `analise_economica_utilidade.py`, `comparador_modelos.py`...

## Como Executar
1. Instale as dependências:
   ```bash
   pip install numpy pandas yfinance matplotlib scipy
   ```
2. Execute o sistema principal:
   ```bash
   python sistema_principal.py
   ```

## Resultados Esperados
O sistema gerará:
1. Gráficos comparativos na pasta `resultados_graficos/`:
   - `funcoes_ativacao.png`: Mostras a curva suave vs a quina rígida.
   - `gradientes.png`: Prova que o gradiente do modelo suave nunca morre.
2. Relatório técnico em `relatorio_risco.txt`.

## Fundamentação Teórica
Baseado na aplicação de Softplus parametrizada:
$$ f(z) = \tau + \frac{1}{\beta} \ln(1 + e^{\beta(z - \tau)}) $$

Isso permite impor $f(z) > \tau$ garantindo diferenciabilidade infinita em todo o domínio.

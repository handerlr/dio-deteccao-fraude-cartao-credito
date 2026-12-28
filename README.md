# Deteccao de fraude em cartao de credito

Projeto de aprendizado de maquina para identificar transacoes fraudulentas em uma base de cartao de credito altamente desbalanceada. O notebook percorre a exploracao dos dados, preparacao, treinamento e comparacao de modelos, ajuste do limiar de decisao e explicabilidade com SHAP.

## O problema

Detectar fraude e um problema de classificacao binaria em que a classe positiva e rara. A base usada tem 284.807 transacoes: 284.315 normais (99,8273%) e 492 fraudulentas (0,1727%). Um classificador que previsse sempre "normal" teria acuracia de aproximadamente 99,83%, mas nao encontraria fraude alguma.

Por isso, a avaliacao da classe de fraude considera principalmente:

- **Recall:** proporcao das fraudes reais encontradas.
- **Precisao:** proporcao dos alertas de fraude que realmente eram fraude.
- **F1-score:** media harmonica entre precisao e recall.

Tambem sao apresentadas a curva ROC e a curva Precisao-Recall. Em bases muito desbalanceadas, a curva Precisao-Recall e especialmente informativa: a precisao mostra o custo dos falsos alertas conforme se tenta aumentar a deteccao.

## Dados

O CSV e carregado diretamente da URL publica indicada no desafio, sem ser incluido no repositorio:

<https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv>

As 31 colunas originais incluem `Time`, `Amount`, as variaveis anonimizadas `V1` a `V28` e `Class` (0 = normal, 1 = fraude). As variaveis `V1` a `V28` foram transformadas por PCA na base de origem; nao representam atributos de cartao diretamente interpretaveis.

Na inspecao inicial, o notebook nao encontrou valores nulos e identificou 1.081 linhas duplicadas. As duplicatas sao reportadas, mas nao removidas neste experimento.

## Preparacao e treinamento

1. Foi criado `Amount_log` com `np.log1p(Amount)`. A coluna `Amount` original foi retirada das features; `Time` e `Amount_log` foram padronizadas com `StandardScaler`.
2. A separacao treino/teste usa 80%/20%, `stratify=y` e `random_state=42`. O conjunto de teste tem 56.962 registros, incluindo 98 fraudes. O scaler e ajustado somente no treino na primeira comparacao.
3. Foram treinados uma Regressao Logistica como baseline, um Random Forest com `class_weight="balanced"` e um XGBoost com `scale_pos_weight` calculado a partir do treino (577,29).
4. As metricas abaixo sao calculadas no mesmo conjunto de teste, inicialmente com o limiar padrao de 0,5:

| Modelo | Precisao (fraude) | Recall (fraude) | F1 (fraude) | Acuracia |
|---|---:|---:|---:|---:|
| Regressao Logistica (baseline) | 0,8243 | 0,6224 | 0,7093 | 0,9991 |
| Random Forest (balanceado) | 0,9059 | 0,7857 | 0,8415 | 0,9995 |
| XGBoost (ponderado) | 0,8710 | **0,8265** | **0,8482** | 0,9995 |

O XGBoost teve o maior recall e F1 nessa comparacao inicial; o Random Forest teve a maior precisao. A acuracia e alta nos tres modelos e, sozinha, nao distingue adequadamente o desempenho sobre fraudes.

As areas sob as curvas na mesma avaliacao foram:

| Modelo | ROC-AUC | PR-AUC (Average Precision) |
|---|---:|---:|
| Regressao Logistica (baseline) | 0,9573 | 0,7388 |
| Random Forest (balanceado) | 0,9573 | 0,8630 |
| XGBoost (ponderado) | **0,9726** | **0,8791** |

## Pipeline, busca e limiar de decisao

Um `Pipeline` combina a padronizacao de `Time` e `Amount_log` com o classificador. O notebook testa o Random Forest com limiares 0,5 e 0,3 e, em seguida, executa `GridSearchCV` sobre um Pipeline com XGBoost. A busca compara 8 combinacoes de hiperparametros em validacao cruzada estratificada de 3 partes, selecionando pelo recall. O melhor resultado medio de recall na validacao cruzada foi **0,8782**, com:

- `learning_rate=0.05`
- `max_depth=3`
- `n_estimators=100`

No XGBoost escolhido pela busca, os resultados no teste mudam com o limiar:

| Limiar | Precisao (fraude) | Recall (fraude) | F1 (fraude) | Acuracia |
|---:|---:|---:|---:|---:|
| 0,5 | 0,1024 | 0,8980 | 0,1839 | 0,9863 |
| **0,3** | **0,0443** | **0,9286** | 0,0845 | 0,9654 |

O limiar 0,3 e mostrado como opcao orientada a maior recall: no teste, encontrou uma parcela maior das fraudes, mas gerou muito mais falsos alertas. A precisao caiu de 10,24% para 4,43% e o F1 tambem caiu. Portanto, 0,3 nao e uma escolha universalmente melhor; e um ponto de operacao para um cenario em que deixar fraudes passarem tem custo elevado e ha capacidade para investigar mais alertas. O limiar deve ser definido com base nos custos e na capacidade operacional.

## Explicabilidade com SHAP

O notebook calcula a importancia global das features do XGBoost e apresenta um grafico SHAP de resumo para todas as fraudes do teste e uma amostra de 1.000 transacoes normais. Na importancia global do modelo, `V14` se destaca, seguido por `V10`, `V17`, `V4` e `V8`.

No grafico SHAP de resumo, valores baixos de `V14` e valores altos de `V4` tendem a contribuir para aumentar a saida de fraude em parte das observacoes. A direcao e a magnitude variam entre transacoes; essa leitura descreve o comportamento do modelo, nao uma causa de fraude.

Como exemplo local, o waterfall de uma fraude corretamente sinalizada pelo modelo no limiar 0,3 mostra probabilidade prevista de **0,9952**. Para essa transacao, `V14`, `V10`, `V17`, `V12` e `V4` estao entre as maiores contribuicoes positivas exibidas. SHAP explica a decisao do modelo nas features fornecidas, mas nao recupera o significado original das variaveis anonimizadas por PCA.

## Diferencas e escolhas deste projeto

- Usa o CSV diretamente pela URL e mantem o arquivo de dados fora do repositorio.
- Compara tres classificadores com metricas da classe positiva, matrizes de confusao e curvas ROC e Precisao-Recall, em vez de usar acuracia como criterio principal.
- Aplica peso de classe no Random Forest e peso positivo no XGBoost para lidar com a raridade das fraudes.
- Faz a busca de hiperparametros do XGBoost com validacao cruzada estratificada e scoring por recall.
- Avalia o efeito de reduzir o limiar e inclui importancia global, resumo SHAP e explicacao local.
- A busca realizada e deliberadamente limitada a 8 combinacoes para manter o experimento executavel. Undersampling, oversampling e features comportamentais temporais ficam como possibilidades para uma proxima iteracao; nao foram implementados neste notebook.

## Como Executar Localmente

Requisitos: Python e acesso a internet para baixar a base. A execucao integral pode levar alguns minutos, principalmente durante a busca de hiperparametros e o calculo de SHAP.

No Windows, abra o PowerShell e execute:

```powershell
git clone https://github.com/handerlr/dio-deteccao-fraude-cartao-credito.git
cd dio-deteccao-fraude-cartao-credito

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter notebook fraude_cartao_credito.ipynb
```

O notebook tambem pode ser executado no Google Colab: faca upload de `fraude_cartao_credito.ipynb` e execute as celulas. Nao e necessario baixar o CSV manualmente; o notebook carrega a base pela URL.

Para executar todas as celulas e gravar novamente as saidas no notebook:

```powershell
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace fraude_cartao_credito.ipynb
```

O notebook `fraude_cartao_credito.ipynb` foi executado de ponta a ponta neste projeto; as celulas de codigo terminaram sem erros e as tabelas, relatorios e graficos foram salvos no proprio arquivo. Avisos de compatibilidade de graficos podem aparecer dependendo das versoes instaladas, sem impedir a execucao.

## Estrutura do Repositorio

```text
.
|-- fraude_cartao_credito.ipynb  # Notebook com codigo, analises, resultados e graficos
|-- README.md                    # Descricao do projeto, metodologia e resultados
|-- requirements.txt             # Dependencias Python
`-- .gitignore                   # Arquivos e diretorios ignorados pelo Git
```


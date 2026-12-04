# Ponderada da Semana 8 · Transformer no abM

**Nome:** Stefanne Victória Andrade Soares

**Matrícula:** A2025.1A.0210

## Contexto e objetivo

A atividade retoma o abM, problema de sequência apresentado na aula de redes recorrentes. Cada exemplo contém letras e um marcador `M` em posição sorteada. A tarefa é prever qual letra aparece `gap` posições antes do marcador. A posição do alvo depende da posição de `M`, por isso a ordem das letras importa.

Na aula, a RNN processa a sequência da esquerda para a direita e responde no último passo. Assim, a informação sobre a letra pedida precisa permanecer no estado da rede até o fim. A ponderada propõe implementar um Transformer pequeno em PyTorch para a mesma tarefa. A autoatenção combina informações de várias posições, e a resposta sai do vetor na posição de `M`. Os experimentos comparam essa abordagem com a RNN simples e a LSTM e avaliam como o Transformer usa a informação de posição.

### Variante da matrícula

| Parâmetro | Valor |
| --- | --- |
| Distância da letra pedida (`gap`) | 2 |
| Letras possíveis (`k = 4`) | `a`, `b`, `c`, `d` |
| Semente de geração dos dados | `509604` |
| Comprimentos avaliados | 16 e 40 posições, incluindo `M` |
| Exemplos por conjunto de treino e de teste | 8.000 e 2.000, respectivamente |

Para um marcador no índice `p`, o alvo está no índice `p - gap`. Por exemplo, em `b a c M d`, o marcador está no índice 3 e a resposta é `a`, no índice `3 - 2 = 1`. O notebook conta os índices a partir de zero.

## Implementação

Em [modelo.py](modelo.py), a codificação senoidal é somada ao embedding de cada símbolo após ser multiplicada por `escala_posicao`. A autoatenção usa projeções lineares para obter consultas, chaves e valores. Em cada cabeça, o produto entre consultas e chaves é dividido por `√d_cabeça` e passa por softmax sobre as posições da sequência. Os pesos obtidos combinam os valores, e a concatenação das cabeças passa pela projeção de saída. As operações de atenção são implementadas diretamente em PyTorch.

Cada bloco do encoder tem uma etapa de atenção e outra de feed-forward, ambas com normalização antes da operação e conexão residual. O Transformer usa dois blocos, embeddings de dimensão 32, duas cabeças de dimensão 16 e 64 unidades na camada intermediária da rede feed-forward. Depois da normalização final, o vetor de `M` passa por um classificador com quatro saídas, uma para cada letra. O modelo tem 17.444 parâmetros treináveis.

Em [analise.py](analise.py), a regra da maioria conta as letras da sequência e retorna a mais frequente. Em caso de empate, prevalece a de menor ID. O teste de troca compara duas cópias da mesma sequência: uma com a letra do alvo alterada e outra com a alteração na vizinha de controle. A troca usa `(s + 1) % k`, em que `s` é o ID da letra. A posição de controle é a anterior ao alvo ou, se o alvo estiver no índice zero, a seguinte.

O arquivo [abm.py](abm.py), fornecido com a atividade, contém a geração dos dados, o laço de treino e as redes recorrentes usadas na comparação.

## Como executar

Na raiz do repositório, em Linux com Python 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.1'
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest testes -q
```

A suíte da atividade tem 20 testes, todos aprovados na execução registrada.

No VS Code, abrir [ponderada.ipynb](ponderada.ipynb), selecionar o interpretador `.venv/bin/python` como kernel e usar **Run All**. A última célula grava `resultados.json`. Salvar o notebook para conservar as saídas.

Para executar pelo terminal com o ambiente ativado:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
  ponderada.ipynb
```

| Configuração dos experimentos | Valor |
| --- | --- |
| Treino por configuração | 30 épocas, lotes de 128 |
| Otimizador e taxa de aprendizado | Adam, 0,003 |
| Função de perda | Entropia cruzada |
| Ambiente da execução entregue | Python 3.12.3, PyTorch 2.15.0+cpu, 2 threads |

## Experimentos e resultados

Os valores das tabelas vêm de [resultados.json](resultados.json). As saídas e os mapas de atenção estão no [notebook executado](ponderada.ipynb).

### Ordem das letras e posições inéditas

Com escala zero, a entrada do Transformer contém somente os embeddings das letras e do marcador. Rearranjar as letras preserva as contagens e, para esse modelo, preserva a previsão em `M`. A regra da maioria é uma referência para medir quanto se consegue acertar usando apenas as contagens.

| Referência no teste padrão | Acurácia |
| --- | ---: |
| Escolha ao acaso entre quatro letras | 25,00% |
| Regra da maioria | 38,45% |
| Transformer sem posição | 37,95% |

O modelo sem posição e a regra da maioria deram a mesma resposta em **83,25%** dos exemplos. Ao aumentar a escala posicional de 0,1 para 0,3, a acurácia passou de **38,75%** para **99,95%**. Nas escalas 1 e 3, chegou a **100%**. Cada escala usa uma semente própria de inicialização e embaralhamento, de modo que os resultados descrevem o desempenho das configurações testadas.

No teste padrão, o Transformer completo acertou as 2.000 sequências, todas diferentes das sequências de treino. Para avaliar especificamente posições inéditas, outro Transformer foi treinado com `M` apenas nos índices 2 a 10. Nesse experimento, acertou **100%** nas posições vistas e **28,50%** com `M` nos índices 11 a 15. O comprimento de 16 posições e o `gap = 2` foram iguais nos dois conjuntos. A queda de 71,50 pontos percentuais indica que a regra aprendida teve pouca transferência para as posições reservadas.

![Acurácia por escala posicional e por posição de M após treino restrito. A linha tracejada indica os 25% esperados ao acaso.](assets/acuracia-posicao.png)

### Atenção e teste de troca

Os mapas do notebook mostram quanto cada cabeça, ao consultar a sequência a partir de `M`, dá de peso a cada posição. A linha vermelha marca o alvo. A tabela resume o peso médio sobre o alvo em todos os exemplos do teste. Com 16 posições, o peso uniforme seria `1/16 = 0,0625`.

| Camada | Cabeça 0 | Cabeça 1 |
| --- | ---: | ---: |
| 0 | 0,0983 | 0,1476 |
| 1 | 0,9592 | 0,7176 |

| Modelo | Predição acompanha a troca no alvo | Predição muda com a troca no controle |
| --- | ---: | ---: |
| Transformer completo | 100% | 0% |
| Transformer sem posição | 36,55% | 26,05% |

Na segunda camada, as duas cabeças concentraram peso no alvo. A troca verifica o efeito sobre a previsão: no modelo completo, a resposta acompanhou o novo alvo em todos os exemplos e continuou igual quando só a vizinha mudou. Sem posição, trocar a vizinha também altera as contagens, o que ajuda a explicar a frequência de mudanças nesse controle.

### Comparação com RNN e LSTM

Em cada comprimento, os três modelos receberam os mesmos dados de treino e de teste. Para o teste em 40 posições, todos foram treinados do zero com sequências desse comprimento.

| Modelo | Parâmetros treináveis | Acurácia em 16 posições | Acurácia em 40 posições |
| --- | ---: | ---: | ---: |
| Transformer | 17.444 | 100% | 100% |
| RNN simples | 13.028 | 99,05% | 99,50% |
| LSTM | 16.100 | 100% | 100% |
| Regra da maioria | — | 38,45% | 33,35% |

Como a RNN responde no fim, o notebook também agrupa a acurácia pela distância entre o alvo e a última posição. A distância é calculada por `(T - 1) - (p - gap)`, em que `T` é o comprimento da sequência. No conjunto de 40 posições, os dez erros da RNN simples ocorreram na faixa de 30 passos ou mais, com acurácia de **98,01%** nessa faixa. O Transformer e a LSTM acertaram todos os exemplos em todas as faixas.

## Resposta ao card do Adalove

**Um Transformer resolve o abM melhor que uma RNN?**

Nesta variante, o Transformer acertou **19 exemplos a mais** que a RNN simples no teste de 16 posições e **10 a mais** no de 40, diferenças de **0,95** e **0,50 ponto percentual**. A LSTM empatou com o Transformer em 100% nos dois testes.

A comparação tem uma execução por configuração e modelos com diferentes números de parâmetros. Para avaliar se a vantagem sobre a RNN simples se mantém, seria necessário repetir os testes com mais sementes e variantes e comparar modelos com orçamentos semelhantes de treino e de parâmetros.

## Caderno da atividade

O [caderno.pdf](caderno.pdf) reúne as contas, as respostas sobre os experimentos e os valores da execução entregue com o notebook.

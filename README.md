# Ponderada · Um Transformer para o abM

Nome: **Stefanne Victória Andrade Soares**

Matrícula: **A2025.1A.0210**

## Objetivo

O abM pede o símbolo que aparece `gap` posições antes do marcador `M`. O alvo na sequência fica no índice `p - gap`, com `p` igual à posição de `M` e índices começando em zero.

Minha matrícula gera `gap = 2`, `k = 4` símbolos (`a`, `b`, `c`, `d`) e semente `509604`. Por exemplo, em `b a c M d`, o marcador está no índice 3 e a resposta é `a`, no índice `3 - 2 = 1`. O protocolo usa 8.000 sequências de treino e 2.000 de teste por conjunto.

## Ambiente e testes

Na raiz do repositório, em Linux com Python 3.12, crie o ambiente virtual e instale as dependências. O PyTorch vem do índice de pacotes para CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.1'
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest testes -q
```

Os 20 testes do starter passaram. O limite de threads reduz a sobrecarga de paralelismo nas operações pequenas do modelo.

## Notebook

No VS Code, abra `ponderada.ipynb` e escolha **Select Kernel → Python Environments → .venv/bin/python**. Use **Run All** e salve o notebook para persistir as saídas. A última célula grava `resultados.json` na raiz.

Para executar e salvar as saídas pelo terminal com o ambiente ativado, rode:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
  ponderada.ipynb
```

O notebook usa 30 épocas, Adam com taxa de aprendizado de 0,003 e lotes de 128. As sementes da inicialização e da ordem dos lotes são definidas pelo starter para cada experimento. Esta execução usou Python 3.12.3 e PyTorch 2.15.0 para CPU, com duas threads.

## Implementação

- **Posição.** A codificação senoidal alterna seno nas dimensões pares e cosseno nas ímpares. O modelo soma o vetor de posição, multiplicado pela escala do experimento, ao embedding do símbolo.
- **Autoatenção.** Cada posição gera uma consulta, uma chave e um vetor de valores. Cada cabeça calcula `softmax(Q Kᵀ / √d_cabeça)` sobre as chaves e usa esses pesos para combinar os valores. O modelo concatena as saídas das cabeças e aplica a projeção de saída.
- **Encoder.** Cada bloco aplica normalização antes da atenção e da rede feed-forward, somando a entrada de cada etapa à sua saída. Depois dos dois blocos e da normalização final, o classificador lê o vetor da posição de `M`.
- **Maioria e teste de troca.** A referência escolhe o símbolo mais frequente entre os IDs válidos e usa o menor ID no empate. O teste de troca gera duas cópias de cada sequência, uma com a troca no alvo e outra com a troca no controle. Mede se a primeira predição acompanha o novo alvo e se a segunda difere da predição original.

Com dimensão 32 e duas cabeças, cada cabeça tem dimensão 16 e os produtos escalares são divididos por `√16 = 4`. Para um lote `B` com `T` posições, as projeções são reorganizadas em `(B, 2, T, 16)` e o mapa de pesos fica em `(B, 2, T, T)`. A matriz de entrada passa por dois blocos e o classificador produz quatro logits por sequência.

Cada bloco tem 4.224 parâmetros nas quatro projeções da atenção, 4.192 na rede feed-forward e 128 nas duas normalizações. São 17.444 parâmetros treináveis no total, contando os dois blocos, os 160 parâmetros do embedding, os 64 da normalização final e os 132 da saída. A tabela senoidal é fixa.

## Resultados

Os valores abaixo vêm de [resultados.json](resultados.json). Os três mapas de atenção estão nas saídas de [ponderada.ipynb](ponderada.ipynb).

### Posição e generalização

![Acurácia por escala posicional e por grupo de posições de M. A escala 0 obteve 37,95%, a escala 0,1 obteve 38,75%, a escala 0,3 obteve 99,95% e as escalas 1 e 3 obtiveram 100%. No treino restrito, os grupos de posições vistas e inéditas obtiveram 100% e 28,50%.](assets/acuracia-posicao.png)

Os dois painéis usam sequências de 16 posições. A linha tracejada representa os 25% de acurácia esperados ao escolher um dos quatro símbolos ao acaso.

A regra da maioria obteve 38,45%. Sem posição, permutar a sequência mantém as contagens dos símbolos e a informação que chega ao classificador na posição de `M`. Entre as 15 posições com símbolos, dado apenas o multiconjunto, a chance de um símbolo ser o alvo é a sua frequência relativa. Isso explica por que contar as ocorrências é uma referência para esse caso. O modelo sem posição concordou com a maioria em 83,25% dos exemplos. Nenhuma das 2.000 sequências do teste padrão apareceu idêntica no treino.

O salto entre as escalas 0,1 e 0,3 ocorreu nesta execução. Como o protocolo usa uma semente distinta para cada escala, a amplitude da codificação, a inicialização e a ordem dos lotes variam juntas nessa comparação.

A diferença de 71,50 pontos percentuais no painel direito indica baixa transferência para as posições reservadas de `M`. Essas posições já existiam nas sequências de treino, onde eram ocupadas pelos demais símbolos. O que muda nesse teste é a posição da consulta em `M`.

### Atenção e efeito das trocas

| Camada | Cabeça 0 | Cabeça 1 |
| --- | ---: | ---: |
| 0 | 0,0983 | 0,1476 |
| 1 | 0,9592 | 0,7176 |

Os valores são os pesos médios da consulta em `M` sobre o alvo. A referência uniforme é `1/16 = 0,0625`. A maior concentração apareceu na cabeça 0 da camada 1, com peso médio de 0,9592.

| Modelo | Segue a troca no alvo | Muda com a troca no controle |
| --- | ---: | ---: |
| Transformer completo | 100% | 0% |
| Transformer sem posição | 36,55% | 26,05% |

O mapa descreve como os pesos de atenção se distribuem. Já a intervenção mede o efeito de substituir um símbolo na resposta final. No teste, o modelo completo respondeu ao novo símbolo do alvo em todos os exemplos e manteve a resposta quando o vizinho de controle mudou. Sem posição, as duas trocas alteram as contagens dos símbolos, o que pode mudar a predição inclusive quando a letra certa permanece a mesma.

### Comparação com RNN e LSTM

| Modelo | Parâmetros treináveis | Acurácia em 16 posições | Acurácia em 40 posições |
| --- | ---: | ---: | ---: |
| Transformer | 17.444 | 100% | 100% |
| RNN simples | 13.028 | 99,05% | 99,50% |
| LSTM | 16.100 | 100% | 100% |
| Regra da maioria | — | 38,45% | 33,35% |

As redes recorrentes respondem no último passo. A distância usada na avaliação é `(T - 1) - (p - gap)`, em passos do alvo até o fim. O Transformer e a LSTM acertaram todos os exemplos em todas as faixas de distância. A RNN simples obteve 99,53%, 98,83% e 98,99% nas faixas 0–4, 5–9 e 10+ de 16 posições. Em 40 posições, acertou 100% nas três faixas abaixo de 30 passos e 98,01% na faixa 30+.

Os três modelos foram treinados do zero com sequências de 40 posições para essa segunda comparação. O resultado mostra que, nesta variante e com esse treino, a LSTM empatou com o Transformer nos dois comprimentos e a RNN simples ficou próxima. Os erros da RNN no conjunto longo se concentraram na faixa mais distante do fim.

## Caderno da atividade

Quando o HTML oficial estiver disponível, baixe e abra o arquivo em um navegador. Use os valores de `resultados.json` para preencher os campos referentes aos experimentos e confira as unidades de cada campo. Ao exportar, salve o PDF como `caderno.pdf` na raiz do repositório.

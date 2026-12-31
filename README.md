# Detecção de fraude em cartão de crédito

## O problema

O objetivo é identificar transações fraudulentas em uma base em que cerca de 0,17% são fraude. Um modelo que responde "não é fraude" para tudo teria mais de 99% de acurácia sem encontrar nenhuma. Por isso a avaliação usa recall, precisão e F1 da classe de fraude, além da curva de precisão e recall.

## Dados

Base: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

Ela é lida direto pelo link e não fica no repositório. `V1` a `V28` são componentes de PCA, `Time` é o momento, `Amount` é o valor e `Class` indica fraude (1) ou normal (0).

## Preparação

- Remoção de linhas duplicadas
- `log1p` em `Amount`
- `Time` convertido em um ciclo de 24 horas
- Divisão estratificada em treino (60%), validação (20%) e teste (20%)
- `StandardScaler` dentro do `Pipeline`, ajustado só com o treino

## Comparação dos modelos (validação, classe fraude)

A validação tem 56.745 transações, das quais 94 são fraudes.

| Modelo | Limiar | Recall | Precisão | F1 | Alarmes falsos | Fraudes perdidas |
|---|---|---|---|---|---|---|
| Regressão logística | 0,5 | 0,915 | 0,053 | 0,100 | 1.545 | 8 |
| Regressão logística | 0,3 | 0,915 | 0,026 | 0,051 | 3.214 | 8 |
| Random Forest | 0,5 | 0,830 | 0,876 | 0,852 | 11 | 16 |
| Random Forest | 0,3 | 0,872 | 0,804 | 0,837 | 20 | 12 |
| XGBoost | 0,5 | 0,883 | 0,798 | 0,838 | 21 | 11 |
| **XGBoost** | **0,3** | **0,894** | **0,683** | **0,774** | **39** | **10** |
| XGBoost ajustado | 0,5 | 0,894 | 0,113 | 0,200 | 661 | 10 |
| XGBoost ajustado | 0,3 | 0,904 | 0,051 | 0,096 | 1.583 | 9 |

O `GridSearchCV`, guiado só pelo recall, escolheu `learning_rate=0.05`, `max_depth=3` e `n_estimators=100`. Essa configuração gerou muitos alarmes falsos, o que mostra o risco de otimizar uma métrica isolada.

## Escolha do modelo e do limiar

Regra: maior recall entre as opções com precisão de pelo menos 50%.

**Escolhido: XGBoost com limiar 0,3.**

Em relação ao limiar 0,5, ele encontrou 1 fraude a mais ao custo de 18 alarmes falsos a mais. É uma escolha discutível: o Random Forest com limiar 0,5 teve o maior F1 (0,852) e só 11 alarmes falsos, mas perdeu 16 fraudes.

## Resultado no teste

| Métrica | Validação | Teste |
|---|---|---|
| Recall | 0,894 | 0,789 |
| Precisão | 0,683 | 0,688 |
| F1 | 0,774 | 0,735 |
| PR-AUC | 0,887 | 0,808 |
| Alarmes falsos | 39 | 34 |
| Fraudes perdidas | 10 de 94 | 20 de 95 |

No teste, o modelo encontrou 75 das 95 fraudes. A precisão se manteve, mas o recall caiu cerca de 10 pontos. Com poucas fraudes em cada conjunto, o recall oscila bastante, e escolher a melhor opção na validação tende a dar um número otimista.

## O que o SHAP mostrou

- **V14, V4 e V12** foram as variáveis que mais pesaram, seguidas de V10.
- Valores baixos de V14, V12 e V10 e valores altos de V4 empurram a decisão para fraude.
- Na transação explicada, que era mesmo fraude, os maiores pesos foram V14 (+4,62), V12 (+2,26), V10 (+1,37) e V16 (+1,14).

Como `V1` a `V28` vêm de PCA, não é possível dizer o que representam no mundo real.

## O que mudei em relação ao roteiro

- Removi linhas duplicadas (1.081 encontradas) antes de dividir os dados
- Separei um conjunto de validação, para não escolher modelo e limiar olhando o teste
- Defini uma precisão mínima, para a escolha não se basear apenas em recall
- Comparei undersampling e oversampling com regressão logística (validação, limiar 0,5):

| Técnica | Recall | Precisão | F1 | Alarmes falsos |
|---|---|---|---|---|
| Undersampling | 0,904 | 0,026 | 0,051 | 3.138 |
| Oversampling (SMOTE) | 0,904 | 0,047 | 0,090 | 1.720 |

As duas tiveram o mesmo recall. O SMOTE gerou menos alarmes falsos, mas a precisão continuou muito baixa.

## Como executar

Abra `deteccao_fraude.ipynb` no Google Colab e use *Ambiente de execução > Executar tudo*.

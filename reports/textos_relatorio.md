# Textos auxiliares para o relatório

## 1. Introdução

Este trabalho tem como objetivo aplicar e comparar técnicas de aprendizado de máquina supervisionado em três tipos de dados: tabulares, textuais e imagens coloridas. Foram utilizadas as bases Dry Bean Dataset, Twitter US Airline Sentiment e Fruits-360 Dataset, mantendo a definição realizada na primeira entrega da disciplina.

O estudo envolve etapas de preparação dos dados, treinamento de modelos clássicos, treinamento de redes neurais, avaliação por métricas quantitativas e desenvolvimento de um protótipo em Streamlit para demonstração dos modelos treinados.

## 2. Bases de dados utilizadas

A base Dry Bean Dataset contém atributos numéricos relacionados a tamanho, forma e características geométricas de grãos de feijão. O rótulo utilizado é a coluna `Class`, que representa a variedade do feijão.

A base Twitter US Airline Sentiment contém textos de tweets relacionados a companhias aéreas dos Estados Unidos. A entrada principal é a coluna `text` e o rótulo é `airline_sentiment`, com as classes positive, negative e neutral.

A base Fruits-360 Dataset contém imagens coloridas organizadas em pastas de classes. Cada pasta representa uma classe de fruta, vegetal, noz ou semente.

## 3. Pré-processamento dos dados

Na base Dry Bean, os atributos numéricos foram separados do rótulo `Class`. O rótulo foi codificado com `LabelEncoder`, os atributos foram padronizados com `StandardScaler` e os dados foram divididos em treino e teste.

Na base Twitter US Airline Sentiment, foram selecionadas as colunas `text` e `airline_sentiment`. Os textos foram convertidos para minúsculas, URLs e menções foram removidas, caracteres especiais desnecessários foram filtrados e espaços duplicados foram eliminados. Em seguida, os textos foram vetorizados com TF-IDF e os rótulos foram codificados.

Na base Fruits-360, as imagens foram carregadas a partir das pastas de classes, redimensionadas para tamanho padrão, normalizadas entre 0 e 1 e codificadas por classe. Para os modelos clássicos, as imagens foram vetorizadas. Para a CNN, as imagens foram mantidas no formato matricial.

## 4. Métodos clássicos de aprendizado de máquina

O método clássico principal utilizado nos três datasets foi Random Forest. Foram avaliadas três configurações de hiperparâmetros, variando a quantidade de árvores e a profundidade máxima. Essa escolha permite comparar modelos mais simples e modelos potencialmente mais expressivos.

Resultados obtidos:

- Melhor Random Forest na base Dry Bean: [INSERIR RESULTADO OBTIDO]
- Melhor Random Forest na base Twitter: [INSERIR RESULTADO OBTIDO]
- Melhor Random Forest na base Fruits-360: [INSERIR RESULTADO OBTIDO]

## 5. Redes neurais com scikit-learn

Foram utilizadas redes MLP por meio da classe `MLPClassifier` do scikit-learn. As arquiteturas variaram em quantidade de camadas ocultas e neurônios, incluindo uma rede simples, uma intermediária e uma mais profunda.

Resultados obtidos:

- Melhor MLP scikit-learn: [INSERIR MELHOR MODELO]
- Acurácia obtida: [INSERIR VALOR DE ACURÁCIA]
- F1-score obtido: [INSERIR RESULTADO OBTIDO]

## 6. Redes neurais com Keras/TensorFlow

Também foram implementadas redes neurais com Keras/TensorFlow. Para dados tabulares e textuais, foram usadas redes densas com camadas `Dense`, regularização por `Dropout` e saída `Softmax`.

Resultados obtidos:

- Melhor rede densa Keras: [INSERIR MELHOR MODELO]
- Acurácia obtida: [INSERIR VALOR DE ACURÁCIA]
- Tempo de execução: [INSERIR TEMPO DE EXECUÇÃO]

## 7. Rede convolucional aplicada à base de imagens

Na base Fruits-360, foi implementada uma rede neural convolucional com camadas `Conv2D`, `MaxPooling2D`, agregação espacial, camadas densas, `Dropout` e saída `Softmax`. Essa arquitetura é adequada para imagens porque as camadas convolucionais extraem padrões espaciais locais, como bordas, cores e formas.

Resultados obtidos:

- Acurácia da CNN: [INSERIR VALOR DE ACURÁCIA]
- F1-score da CNN: [INSERIR RESULTADO OBTIDO]
- Comportamento do loss por época: [INSERIR RESULTADO OBTIDO]

## 8. Protótipo desenvolvido

O protótipo foi desenvolvido com Streamlit. A aplicação apresenta as bases utilizadas, permite demonstrar a classificação de sentimento a partir de um texto digitado pelo usuário, permite classificar manualmente atributos da base Dry Bean quando o modelo treinado estiver disponível e exibe tabelas, gráficos e matrizes de confusão gerados pelos experimentos.

## 9. Métricas de avaliação

As métricas utilizadas foram accuracy, precision, recall e F1-score. Também foram registrados o tempo de treinamento e o tempo de predição. A matriz de confusão foi gerada para o melhor modelo de cada dataset.

## 10. Análise comparativa dos resultados

A análise comparativa deve considerar o desempenho preditivo e o custo computacional dos modelos. O melhor modelo para cada base deve ser escolhido principalmente pelo F1-score, especialmente quando houver desequilíbrio entre classes.

Síntese comparativa:

- Melhor modelo na base Dry Bean: [INSERIR MELHOR MODELO]
- Melhor modelo na base Twitter Sentiment: [INSERIR MELHOR MODELO]
- Melhor modelo na base Fruits-360: [INSERIR MELHOR MODELO]
- Modelo com maior custo de treinamento: [INSERIR RESULTADO OBTIDO]

## 11. Considerações finais

O projeto permitiu comparar modelos clássicos e redes neurais em diferentes tipos de dados. A separação entre scripts de treinamento e aplicação Streamlit facilita a execução dos experimentos e a apresentação dos resultados. Como trabalhos futuros, seria possível ampliar a quantidade de classes do Fruits-360, testar novas arquiteturas e realizar ajustes mais detalhados de hiperparâmetros.

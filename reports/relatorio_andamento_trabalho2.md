# Relatório de andamento do Trabalho 2

## 1. Identificação e objetivo do trabalho

Este relatório apresenta o andamento do Trabalho 2 da disciplina **Inteligência Artificial: Mineração de Dados**, do curso de Engenharia de Software da Univates.

O objetivo geral do trabalho é desenvolver uma aplicação acadêmica de classificação supervisionada comparando métodos clássicos de aprendizado de máquina e redes neurais em três tipos de dados: dados tabulares, textos e imagens coloridas.

As bases definidas na primeira entrega foram mantidas:

- **Dry Bean Dataset**, para classificação tabular de variedades de feijão.
- **Twitter US Airline Sentiment**, para classificação textual de sentimento.
- **Fruits-360 Dataset**, para classificação de imagens coloridas.

Até o momento, estima-se que aproximadamente **60% a 70% do trabalho esteja desenvolvido**, considerando a estrutura do projeto, os scripts de pré-processamento, parte dos treinamentos, a geração inicial de resultados e o protótipo em Streamlit.

## 2. Atividades já desenvolvidas

Até esta etapa, foi criada a estrutura principal do projeto em Python, organizada em pastas para dados, modelos, resultados, códigos-fonte, aplicação e relatório. A estrutura foi pensada para facilitar a execução dos experimentos e a apresentação acadêmica do trabalho.

Foram implementados scripts separados para:

- carregamento e preparação dos dados;
- pré-processamento da base tabular Dry Bean;
- pré-processamento da base textual Twitter US Airline Sentiment;
- carregamento e preparação da base de imagens Fruits-360;
- treinamento de modelos clássicos com Random Forest;
- treinamento de redes neurais com `MLPClassifier` do scikit-learn;
- treinamento de redes neurais com Keras/TensorFlow;
- geração de métricas;
- salvamento de modelos treinados;
- geração de matrizes de confusão;
- geração de gráficos comparativos;
- protótipo de aplicação com Streamlit.

Também foi implementado um script auxiliar para baixar/importar datasets automaticamente, usando `ucimlrepo` para a base Dry Bean e `kagglehub` para as bases disponíveis no Kaggle.

## 3. Protótipo da aplicação

Foi desenvolvido um protótipo inicial em **Streamlit**, com menu lateral e múltiplas seções. A aplicação já possui páginas para:

- apresentação inicial do projeto;
- descrição das bases de dados utilizadas;
- classificação de sentimento com modelo treinado;
- classificação da base Dry Bean por entrada manual de atributos;
- exibição dos resultados dos experimentos;
- exibição das matrizes de confusão;
- visualização dos gráficos de treinamento das redes neurais;
- explicação geral sobre o projeto.

O protótipo já foi executado localmente com sucesso e abriu corretamente no navegador pelo endereço `localhost:8501`.

## 4. Resultados parciais obtidos

Até o momento, foram executados treinamentos para as bases **Dry Bean Dataset** e **Twitter US Airline Sentiment**. Os resultados ainda são considerados parciais, pois a base Fruits-360 ainda precisa ser treinada e os gráficos comparativos finais ainda serão consolidados.

### 4.1 Dry Bean Dataset

Na base Dry Bean, foram testados modelos Random Forest, MLP com scikit-learn e uma rede densa com Keras/TensorFlow.

O melhor resultado parcial na base Dry Bean foi obtido pelo modelo **MLP scikit-learn simples**, com os seguintes resultados:

- Accuracy: aproximadamente **0,9247**
- Precision: aproximadamente **0,9247**
- Recall: aproximadamente **0,9247**
- F1-score: aproximadamente **0,9246**
- Tempo de treinamento: aproximadamente **1,41 segundos**

Entre os modelos Random Forest, a melhor configuração parcial foi:

- `n_estimators=300`
- `max_depth=20`
- Accuracy: aproximadamente **0,9214**
- F1-score: aproximadamente **0,9213**

Esses resultados indicam que, até o momento, os modelos testados apresentam desempenho semelhante na base tabular, com pequena vantagem para a MLP simples.

### 4.2 Twitter US Airline Sentiment

Na base textual Twitter US Airline Sentiment, foram aplicadas etapas de limpeza textual, vetorização com TF-IDF e treinamento de modelos Random Forest, MLP scikit-learn e rede densa Keras.

O melhor resultado parcial foi obtido pelo modelo **MLP scikit-learn simples**, com:

- Accuracy: aproximadamente **0,8064**
- Precision: aproximadamente **0,7992**
- Recall: aproximadamente **0,8064**
- F1-score: aproximadamente **0,7983**
- Tempo de treinamento: aproximadamente **9,15 segundos**

Entre os modelos Random Forest, a melhor configuração parcial foi a configuração com:

- `n_estimators=100`
- `max_depth=None`
- Accuracy: aproximadamente **0,7602**
- F1-score: aproximadamente **0,7371**

Esses resultados indicam que, para a base textual, a MLP apresentou desempenho superior ao Random Forest nos testes parciais. A rede densa Keras também apresentou resultado competitivo, com F1-score aproximado de **0,7724**, mas ainda abaixo da melhor MLP scikit-learn.

## 5. Atividades que ainda serão desenvolvidas

As próximas etapas do trabalho envolvem finalizar os experimentos, principalmente com a base de imagens Fruits-360.

Ainda será necessário:

- baixar/importar e organizar completamente a base Fruits-360;
- treinar Random Forest com três configurações de hiperparâmetros para imagens vetorizadas;
- treinar MLP scikit-learn com imagens vetorizadas;
- treinar uma CNN com Keras/TensorFlow para a base Fruits-360;
- salvar o histórico de treinamento da CNN;
- gerar gráficos de accuracy e loss por época;
- gerar matriz de confusão para o melhor modelo da base Fruits-360;
- gerar gráficos comparativos finais entre todos os modelos e datasets;
- revisar o protótipo Streamlit com os resultados completos;
- preencher o relatório final com os resultados definitivos;
- elaborar a análise comparativa final entre métodos clássicos e redes neurais.

## 6. Dificuldades encontradas

Uma dificuldade inicial foi a organização dos datasets, pois cada base possui uma forma diferente de disponibilização. A base Dry Bean pôde ser importada pela biblioteca `ucimlrepo`, enquanto as bases do Kaggle exigem download via `kagglehub` ou organização manual dos arquivos.

Outra dificuldade foi o ajuste dos caminhos de importação dos scripts Python. Inicialmente, ao executar arquivos diretamente pelo terminal, ocorreu erro de importação do pacote `src`. Esse problema foi corrigido com ajuste nos scripts para reconhecerem a raiz do projeto.

Também foi observado que o TensorFlow em Windows nativo não utiliza GPU nas versões mais recentes, o que pode aumentar o tempo de treinamento das redes neurais, especialmente na base Fruits-360.

Além disso, a base Fruits-360 é grande, podendo ocupar vários GB e exigir maior tempo de download e processamento. Por esse motivo, está prevista a execução com subconjunto reduzido de classes e imagens por classe, permitindo viabilizar o treinamento dentro do tempo disponível.

Na base textual, uma limitação importante é que o dataset Twitter US Airline Sentiment contém textos em inglês. Assim, o protótipo de classificação de sentimento deve ser demonstrado preferencialmente com frases em inglês, pois entradas em português podem gerar classificações menos confiáveis.

## 7. Situação atual do projeto

No momento, o projeto já possui estrutura organizada, scripts de treinamento implementados, dois datasets treinados parcialmente, modelos salvos, métricas geradas e interface Streamlit funcional.

O trabalho ainda não está finalizado, pois falta principalmente concluir a execução da base Fruits-360, consolidar os gráficos finais, revisar a interpretação dos resultados e finalizar o texto do relatório final.

De forma geral, o andamento é considerado satisfatório, com a maior parte da estrutura técnica já implementada e os próximos passos concentrados na finalização dos experimentos e análise dos resultados.

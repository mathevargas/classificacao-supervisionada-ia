# Classificação Supervisionada com Streamlit

Projeto acadêmico da disciplina **Inteligência Artificial: Mineração de Dados**, desenvolvido para comparar métodos de aprendizado de máquina supervisionado em três tipos de dados: tabulares, textuais e imagens coloridas.

## Sobre o projeto

O trabalho utiliza três bases públicas:

- **Dry Bean Dataset**: dados tabulares para classificação da variedade do feijão.
- **Twitter US Airline Sentiment**: dados textuais para classificação de sentimento em tweets.
- **Fruits-360 Dataset**: imagens coloridas para classificação de frutas e alimentos.

Foram aplicados modelos clássicos e redes neurais, incluindo **Random Forest**, **MLP com scikit-learn**, redes densas com **Keras/TensorFlow** e uma **CNN** para a base de imagens.

## Protótipo

A aplicação foi desenvolvida em **Streamlit** e permite demonstrar o funcionamento dos modelos treinados. O protótipo possui exemplos para dados textuais, tabulares e imagens, além de páginas para visualização dos resultados dos experimentos.

## Resultados

Os resultados gerados incluem:

- métricas de avaliação, como accuracy, precision, recall e F1-score;
- tempo de treinamento e predição;
- gráficos comparativos;
- matrizes de confusão;
- histórico de treinamento das redes neurais.

Os arquivos de resultados ficam organizados na pasta `results/`.

## Tecnologias utilizadas

- Python
- pandas e numpy
- scikit-learn
- TensorFlow/Keras
- Streamlit
- matplotlib, seaborn e plotly

## Execução da aplicação

Para executar o protótipo localmente:

```bash
.venv\Scripts\python.exe -m streamlit run app/app.py
```

## Observação

Os modelos e resultados foram gerados previamente por scripts de treinamento. A aplicação Streamlit carrega esses arquivos para demonstrar as classificações e apresentar os resultados obtidos.

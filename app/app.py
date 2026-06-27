from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.twitter import clean_tweet
from src.utils.paths import RAW_DIR


MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
METRICS_PATH = RESULTS_DIR / "metrics" / "all_results.csv"


st.set_page_config(
    page_title="Classificação Supervisionada - IA",
    layout="wide",
)


def load_joblib(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return pd.read_csv(METRICS_PATH)
    return pd.DataFrame()


@st.cache_data
def load_dry_bean_samples():
    csv_path = RAW_DIR / "dry_bean" / "Dry_Bean_Dataset.csv"
    xlsx_path = RAW_DIR / "dry_bean" / "Dry_Bean_Dataset.xlsx"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    if xlsx_path.exists():
        return pd.read_excel(xlsx_path)
    return pd.DataFrame()


@st.cache_resource
def load_keras_model(path: str):
    from tensorflow import keras

    model_path = Path(path)
    if not model_path.exists():
        return None
    return keras.models.load_model(model_path)


@st.cache_data
def list_fruits_examples():
    training_dir = RAW_DIR / "fruits360" / "Training"
    if not training_dir.exists():
        return {}
    examples = {}
    for class_dir in sorted(path for path in training_dir.iterdir() if path.is_dir()):
        images = sorted(
            [
                *class_dir.glob("*.jpg"),
                *class_dir.glob("*.jpeg"),
                *class_dir.glob("*.png"),
            ]
        )
        if images:
            examples[class_dir.name] = str(images[0])
    return examples


def best_sklearn_model_file(dataset_name: str, model_dir: Path, fallback: list[str]):
    df = load_metrics()
    if not df.empty:
        subset = df[(df["dataset"] == dataset_name) & (~df["modelo"].str.contains("Keras", case=False, na=False))]
        if not subset.empty:
            best_model_name = subset.sort_values("f1_score", ascending=False).iloc[0]["modelo"]
            name_map = {
                "Random Forest config 1": "random_forest_config_1.joblib",
                "Random Forest config 2": "random_forest_config_2.joblib",
                "Random Forest config 3": "random_forest_config_3.joblib",
                "MLP scikit-learn": "mlp_sklearn.joblib",
                "MLP scikit-learn 1": "mlp_sklearn_1.joblib",
                "MLP scikit-learn 2": "mlp_sklearn_2.joblib",
                "MLP scikit-learn 3": "mlp_sklearn_3.joblib",
            }
            candidate = name_map.get(best_model_name)
            if candidate:
                model = load_joblib(model_dir / candidate)
                if model is not None:
                    return model, candidate

    for candidate in fallback:
        model = load_joblib(model_dir / candidate)
        if model is not None:
            return model, candidate
    return None, None


def show_missing(path: Path, command: str):
    st.warning(f"Arquivo ainda não encontrado: `{path}`")
    st.code(command, language="bash")


def page_home():
    st.markdown(
        """
        <style>
        .hero-box {
            border: 1px solid #dbe4f0;
            border-radius: 8px;
            padding: 28px 30px;
            background: linear-gradient(135deg, #f8fbff 0%, #eef5fb 100%);
            margin-bottom: 24px;
        }
        .hero-kicker {
            color: #52677a;
            font-size: 0.9rem;
            font-weight: 600;
            letter-spacing: .04em;
            text-transform: uppercase;
            margin-bottom: 8px;
        }
        .hero-title {
            color: #17233a;
            font-size: 2.25rem;
            font-weight: 800;
            line-height: 1.12;
            margin-bottom: 12px;
        }
        .hero-text {
            color: #334155;
            font-size: 1.05rem;
            max-width: 860px;
            margin: 0;
        }
        .dataset-card {
            border: 1px solid #e1e8f0;
            border-radius: 8px;
            padding: 18px 18px 16px 18px;
            background: #ffffff;
            min-height: 145px;
        }
        .dataset-icon {
            font-size: 1.7rem;
            margin-bottom: 8px;
        }
        .dataset-title {
            color: #17233a;
            font-size: 1.15rem;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .dataset-type {
            color: #0f766e;
            font-weight: 600;
            margin-bottom: 8px;
        }
        .dataset-desc {
            color: #5b6777;
            font-size: 0.93rem;
            margin: 0;
        }
        .flow-box {
            border-left: 4px solid #2563eb;
            padding: 12px 16px;
            background: #f8fafc;
            border-radius: 6px;
            color: #334155;
        }
        </style>
        <div class="hero-box">
            <div class="hero-kicker">Inteligência Artificial • Mineração de Dados</div>
            <div class="hero-title">Classificação supervisionada em três formatos de dados</div>
            <p class="hero-text">
                Comparação entre métodos clássicos e redes neurais aplicados a dados tabulares,
                textos e imagens coloridas, com protótipo interativo em Streamlit.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="dataset-card">
                <div class="dataset-icon">◼</div>
                <div class="dataset-title">Dry Bean</div>
                <div class="dataset-type">Dados tabulares</div>
                <p class="dataset-desc">Classificação da variedade do feijão a partir de medidas numéricas de forma e tamanho.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="dataset-card">
                <div class="dataset-icon">💬</div>
                <div class="dataset-title">Twitter Sentiment</div>
                <div class="dataset-type">Dados textuais</div>
                <p class="dataset-desc">Classificação de sentimento em tweets como positivo, negativo ou neutro.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="dataset-card">
                <div class="dataset-icon">🍎</div>
                <div class="dataset-title">Fruits-360</div>
                <div class="dataset-type">Imagens coloridas</div>
                <p class="dataset-desc">Classificação de frutas e alimentos usando imagens RGB e rede convolucional.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown(
            """
            <div class="flow-box">
                <strong>Fluxo do projeto:</strong> preparação dos dados → treinamento dos modelos → avaliação por métricas → demonstração no protótipo.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="flow-box">
                <strong>Modelos:</strong> Random Forest, MLP scikit-learn, Keras/TensorFlow e CNN.
            </div>
            """,
            unsafe_allow_html=True,
        )

def show_datasets_section():
    st.title("Bases de Dados")
    datasets = [
        {
            "nome": "Dry Bean Dataset",
            "tipo": "Dados tabulares",
            "fonte": "UCI Machine Learning Repository",
            "link": "https://archive.ics.uci.edu/dataset/602/dry+bean+dataset",
            "rotulo": "Class",
            "objetivo": "Classificar a variedade do feijão por atributos numéricos de forma e tamanho.",
            "atributos": "Area, Perimeter, eixos, Eccentricity, ConvexArea, Roundness, Compactness e ShapeFactors.",
        },
        {
            "nome": "Twitter US Airline Sentiment",
            "tipo": "Dados textuais",
            "fonte": "Kaggle",
            "link": "https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment",
            "rotulo": "airline_sentiment",
            "objetivo": "Classificar tweets como positive, negative ou neutral.",
            "atributos": "Entrada principal: coluna text.",
        },
        {
            "nome": "Fruits-360 Dataset",
            "tipo": "Imagens coloridas",
            "fonte": "Kaggle",
            "link": "https://www.kaggle.com/datasets/moltean/fruits",
            "rotulo": "Nome da pasta/classe da imagem",
            "objetivo": "Classificar frutas, vegetais, nozes ou sementes a partir de imagens RGB.",
            "atributos": "Imagens redimensionadas e pixels normalizados entre 0 e 1.",
        },
    ]
    for item in datasets:
        with st.container(border=True):
            st.subheader(item["nome"])
            st.write(f"**Tipo:** {item['tipo']}")
            st.write(f"**Fonte:** [{item['fonte']}]({item['link']})")
            st.write(f"**Rótulo:** {item['rotulo']}")
            st.write(f"**Objetivo:** {item['objetivo']}")
            st.write(f"**Características:** {item['atributos']}")


def page_datasets():
    show_datasets_section()


def page_sentiment():
    st.subheader("Texto: Classificação de Sentimento")
    st.write("Digite um comentário em inglês para o modelo classificar como positivo, negativo ou neutro.")

    model_dir = MODELS_DIR / "twitter_sentiment"
    model, model_file = best_sklearn_model_file(
        "Twitter US Airline Sentiment",
        model_dir,
        ["mlp_sklearn_1.joblib", "random_forest_config_1.joblib", "mlp_sklearn_2.joblib"],
    )
    if model_file:
        st.caption(f"Modelo carregado: `{model_file}`")
    vectorizer = load_joblib(model_dir / "tfidf_vectorizer.joblib")
    encoder = load_joblib(model_dir / "label_encoder.joblib")

    tweet = st.text_area("Digite um tweet ou comentário em inglês:", height=120)
    if model is None or vectorizer is None or encoder is None:
        show_missing(model_dir, "python src/training/train_twitter.py")
        return

    classify_text = st.button("Classificar texto", type="primary")
    if classify_text and tweet.strip():
        cleaned = clean_tweet(tweet)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]
        label = encoder.inverse_transform([prediction])[0]
        st.success(f"Sentimento previsto: **{label}**")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(vector)[0]
            prob_df = pd.DataFrame({"classe": encoder.classes_, "probabilidade": probabilities})
            fig = px.bar(
                prob_df,
                x="classe",
                y="probabilidade",
                color="classe",
                range_y=[0, 1],
                title="Probabilidade por classe",
            )
            st.plotly_chart(fig, use_container_width=True)
        st.caption("O gráfico é atualizado quando o texto é alterado.")
    elif classify_text:
        st.warning("Digite uma frase antes de classificar.")
    else:
        st.info("Digite uma frase e clique em Classificar texto.")


def page_dry_bean():
    st.subheader("Dados tabulares: Classificação Dry Bean")
    model_dir = MODELS_DIR / "dry_bean"
    model, model_file = best_sklearn_model_file(
        "Dry Bean Dataset",
        model_dir,
        ["mlp_sklearn_1.joblib", "random_forest_config_3.joblib", "random_forest_config_1.joblib"],
    )
    if model_file:
        st.caption(f"Modelo carregado: `{model_file}`")
    scaler = load_joblib(model_dir / "scaler.joblib")
    encoder = load_joblib(model_dir / "label_encoder.joblib")
    feature_names = load_joblib(model_dir / "feature_names.joblib")

    if feature_names is None:
        feature_names = [
            "Area",
            "Perimeter",
            "MajorAxisLength",
            "MinorAxisLength",
            "AspectRation",
            "Eccentricity",
            "ConvexArea",
            "EquivDiameter",
            "Extent",
            "Solidity",
            "roundness",
            "Compactness",
            "ShapeFactor1",
            "ShapeFactor2",
            "ShapeFactor3",
            "ShapeFactor4",
        ]

    samples = load_dry_bean_samples()
    selected_sample = None
    if not samples.empty and "Class" in samples.columns:
        st.write("Escolha uma variedade real de feijão da base. O sistema usa uma amostra dessa variedade para testar o modelo.")
        class_options = sorted(samples["Class"].unique())
        sample_class = st.selectbox("Variedade real do feijão", class_options, index=0)
        class_rows = samples[samples["Class"] == sample_class].reset_index(drop=True)
        selected_sample = class_rows.iloc[0]
        st.caption(f"Amostra real selecionada da variedade `{selected_sample['Class']}`.")
    else:
        st.info("Base Dry Bean não encontrada para preenchimento automático. Use os campos manuais abaixo.")

    values = {}
    with st.expander("Ver ou editar atributos numéricos usados pelo modelo"):
        columns = st.columns(4)
        for index, feature in enumerate(feature_names):
            default_value = 0.0
            if selected_sample is not None and feature in selected_sample.index:
                default_value = float(selected_sample[feature])
            with columns[index % 4]:
                values[feature] = st.number_input(feature, value=default_value, format="%.6f")

    if model is None or scaler is None or encoder is None:
        show_missing(model_dir, "python src/training/train_dry_bean.py")
        return

    if st.button("Classificar feijão", type="primary"):
        row = pd.DataFrame([[values[name] for name in feature_names]], columns=feature_names)
        scaled = scaler.transform(row)
        prediction = model.predict(scaled)[0]
        predicted_label = encoder.inverse_transform([prediction])[0]
        st.success(f"Variedade prevista pelo modelo: **{predicted_label}**")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(scaled)[0]
            prob_df = pd.DataFrame({"variedade": encoder.classes_, "confiança": probabilities})
            fig = px.bar(
                prob_df,
                x="variedade",
                y="confiança",
                color="variedade",
                range_y=[0, 1],
                title="Confiança do modelo para cada variedade",
            )
            st.plotly_chart(fig, use_container_width=True)
        st.caption("O gráfico mostra o quanto o modelo considera cada variedade provável para a amostra escolhida.")


def page_fruits360():
    st.subheader("Imagem: Classificação Fruits-360")
    st.write("Escolha uma imagem real da base usada no treinamento reduzido da CNN.")

    model_dir = MODELS_DIR / "fruits360"
    model = load_keras_model(str(model_dir / "cnn_fruits360.keras"))
    encoder = load_joblib(model_dir / "label_encoder.joblib")
    if model is None or encoder is None:
        show_missing(model_dir, "python src/training/train_fruits360.py")
        return

    image = None

    examples = list_fruits_examples()
    available_classes = [name for name in encoder.classes_ if name in examples]
    if not available_classes:
        st.warning("Não encontrei exemplos das classes usadas no treinamento reduzido.")
        return
    selected_class = st.selectbox("Classe de exemplo", available_classes)
    image = Image.open(examples[selected_class]).convert("RGB")
    st.caption(f"Imagem real selecionada da classe `{selected_class}`.")

    if image is None:
        st.info("Escolha uma imagem da base para ver a classificação.")
        return

    left, right = st.columns([1, 2])
    with left:
        st.image(image, caption="Imagem analisada", use_container_width=True)

    with right:
        if st.button("Classificar imagem", type="primary"):
            prepared = image.resize((64, 64))
            x = np.array(prepared).astype("float32") / 255.0
            x = np.expand_dims(x, axis=0)
            probabilities = model.predict(x, verbose=0)[0]
            prediction = int(np.argmax(probabilities))
            label = encoder.inverse_transform([prediction])[0]

            st.success(f"Classe prevista pela CNN: **{label}**")
            prob_df = pd.DataFrame({"classe": encoder.classes_, "probabilidade": probabilities})
            fig = px.bar(
                prob_df,
                x="classe",
                y="probabilidade",
                color="classe",
                range_y=[0, 1],
                title="Probabilidade por classe",
            )
            st.plotly_chart(fig, use_container_width=True)


def page_prototype():
    st.title("Protótipo de Classificação")
    st.write("Demonstração prática dos modelos treinados com entrada de dados e resultado na tela.")
    tab_text, tab_table, tab_image = st.tabs(["Texto", "Dados tabulares", "Imagem"])
    with tab_text:
        page_sentiment()
    with tab_table:
        page_dry_bean()
    with tab_image:
        page_fruits360()


def page_results():
    st.title("Resultados dos Experimentos")
    df = load_metrics()
    if df.empty:
        show_missing(METRICS_PATH, "python src/training/train_dry_bean.py\npython src/training/train_twitter.py\npython src/training/train_fruits360.py")
        return

    tab_tables, tab_charts, tab_confusion, tab_neural = st.tabs(
        ["Tabelas", "Gráficos comparativos", "Matrizes de confusão", "Redes neurais"]
    )

    with tab_tables:
        datasets = st.multiselect(
            "Filtrar por dataset",
            sorted(df["dataset"].unique()),
            default=sorted(df["dataset"].unique()),
        )
        filtered = df[df["dataset"].isin(datasets)]
        st.dataframe(filtered, use_container_width=True)

        best = filtered.sort_values("f1_score", ascending=False).groupby("dataset").head(1)
        st.subheader("Melhor modelo por base")
        st.dataframe(
            best[["dataset", "modelo", "accuracy", "precision", "recall", "f1_score", "tempo_treinamento"]],
            use_container_width=True,
        )
        st.info("Esta tabela resume quais modelos tiveram melhor desempenho em cada base.")

    with tab_charts:
        plot_files = [
            ("Accuracy dos modelos", "comparacao_accuracy.png"),
            ("F1-score dos modelos", "comparacao_f1_score.png"),
            ("Precision, recall e F1-score", "comparacao_precision_recall_f1.png"),
            ("Tempo de treinamento", "comparacao_tempo_treinamento.png"),
        ]
        for title, filename in plot_files:
            path = RESULTS_DIR / "plots" / filename
            if path.exists():
                st.subheader(title)
                st.image(str(path), use_container_width=True)

    with tab_confusion:
        files = sorted((RESULTS_DIR / "confusion_matrices").glob("*.png"))
        if not files:
            show_missing(RESULTS_DIR / "confusion_matrices", "python src/training/train_dry_bean.py\npython src/training/train_twitter.py\npython src/training/train_fruits360.py")
        for file in files:
            st.subheader(file.stem.replace("_", " ").title())
            st.image(str(file), use_container_width=True)

    with tab_neural:
        files = sorted((RESULTS_DIR / "plots").glob("*accuracy.png")) + sorted((RESULTS_DIR / "plots").glob("*loss.png"))
        files = [file for file in files if not file.name.startswith("comparacao_")]
        if not files:
            show_missing(RESULTS_DIR / "plots", "python src/evaluation/generate_plots.py")
        for file in files:
            st.subheader(file.stem.replace("_", " ").title())
            st.image(str(file), use_container_width=True)


def page_confusion():
    st.title("Matrizes de Confusão")
    files = sorted((RESULTS_DIR / "confusion_matrices").glob("*.png"))
    if not files:
        show_missing(RESULTS_DIR / "confusion_matrices", "python src/training/train_dry_bean.py\npython src/training/train_twitter.py\npython src/training/train_fruits360.py")
        return
    for file in files:
        st.subheader(file.stem.replace("_", " ").title())
        st.image(str(file), use_container_width=True)


def page_neural_training():
    st.title("Treinamento das Redes Neurais")
    files = sorted((RESULTS_DIR / "plots").glob("*accuracy.png")) + sorted((RESULTS_DIR / "plots").glob("*loss.png"))
    if not files:
        show_missing(RESULTS_DIR / "plots", "python src/evaluation/generate_plots.py")
        return
    for file in files:
        st.subheader(file.stem.replace("_", " ").title())
        st.image(str(file), use_container_width=True)
    st.write(
        "Os gráficos de loss e accuracy ajudam a observar aprendizado, estabilidade e possíveis sinais de overfitting, "
        "principalmente quando há grande diferença entre treino e validação."
    )


def page_about():
    st.title("Sobre o Projeto")
    st.write(
        """
        Esta aplicação é um protótipo acadêmico. Os modelos são treinados previamente por scripts Python
        e o Streamlit é usado para demonstrar entrada de dados, aplicação do modelo e visualização de resultados.

        Os resultados dependem dos dados baixados, do pré-processamento aplicado, dos hiperparâmetros escolhidos
        e das arquiteturas de redes neurais executadas. Por isso, as tabelas e gráficos são carregados dos arquivos
        realmente gerados durante o treinamento.
        """
    )


PAGES = {
    "Página inicial": page_home,
    "Protótipo": page_prototype,
    "Resultados dos Experimentos": page_results,
    "Sobre o Projeto": page_about,
}


st.sidebar.title("Menu")
selected_page = st.sidebar.radio("Navegação", list(PAGES.keys()))
st.sidebar.divider()
st.sidebar.caption("Projeto acadêmico de IA e Mineração de Dados")
PAGES[selected_page]()




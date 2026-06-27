from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "relatorio_andamento_trabalho2.docx"


HEADING_BLUE = RGBColor(46, 116, 181)
HEADING_DARK = RGBColor(31, 77, 120)
MUTED = RGBColor(89, 89, 89)
LIGHT_FILL = "F2F4F7"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_width(cell, width_dxa: int) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.first_child_found_in("w:tcW")
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_dxa))
    tc_w.set(qn("w:type"), "dxa")


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "D9E2F3")


def set_table_width(table, width_dxa: int = 9360) -> None:
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(width_dxa))
    tbl_w.set(qn("w:type"), "dxa")


def style_run(run, size=None, bold=False, color=None) -> None:
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    if size:
        run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = color


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    paragraph = doc.add_paragraph(style=f"Heading {level}")
    run = paragraph.add_run(text)
    if level == 1:
        style_run(run, 16, True, HEADING_BLUE)
    elif level == 2:
        style_run(run, 13, True, HEADING_BLUE)
    else:
        style_run(run, 12, True, HEADING_DARK)


def add_paragraph(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.10
    run = paragraph.add_run(text)
    style_run(run, 11)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(6)
        paragraph.paragraph_format.line_spacing = 1.10
        run = paragraph.add_run(item)
        style_run(run, 11)


def add_results_table(doc: Document) -> None:
    add_heading(doc, "Resumo dos resultados parciais", 2)
    rows = [
        ["Dataset", "Melhor modelo parcial", "Accuracy", "F1-score", "Observação"],
        ["Dry Bean", "MLP scikit-learn simples", "0,9247", "0,9246", "Pequena vantagem sobre Random Forest e Keras densa."],
        ["Twitter Sentiment", "MLP scikit-learn simples", "0,8064", "0,7983", "Melhor desempenho parcial após TF-IDF."],
        ["Fruits-360", "Ainda não consolidado", "-", "-", "Treinamento da CNN e dos modelos clássicos ainda será finalizado."],
    ]
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.autofit = False
    set_table_width(table)
    set_table_borders(table)
    widths = [1600, 2300, 1100, 1100, 3260]

    for row_idx, row in enumerate(rows):
        cells = table.rows[row_idx].cells
        for col_idx, text in enumerate(row):
            cell = cells[col_idx]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_width(cell, widths[col_idx])
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            run = paragraph.add_run(text)
            style_run(run, 9.5, row_idx == 0)
            if row_idx == 0:
                set_cell_shading(cell, LIGHT_FILL)


def build_document() -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for style_name, size, color in [
        ("Heading 1", 16, HEADING_BLUE),
        ("Heading 2", 13, HEADING_BLUE),
        ("Heading 3", 12, HEADING_DARK),
    ]:
        style = styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(12 if style_name != "Heading 1" else 16)
        style.paragraph_format.space_after = Pt(6)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(4)
    run = title.add_run("Relatório de Andamento do Trabalho 2")
    style_run(run, 20, True, RGBColor(11, 37, 69))

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(12)
    run = subtitle.add_run("Inteligência Artificial: Mineração de Dados")
    style_run(run, 12, False, MUTED)

    add_heading(doc, "1. Identificação e objetivo do trabalho", 1)
    add_paragraph(
        doc,
        "Este relatório apresenta o andamento do Trabalho 2 da disciplina Inteligência Artificial: Mineração de Dados, "
        "do curso de Engenharia de Software da Univates.",
    )
    add_paragraph(
        doc,
        "O objetivo geral do trabalho é desenvolver uma aplicação acadêmica de classificação supervisionada comparando "
        "métodos clássicos de aprendizado de máquina e redes neurais em três tipos de dados: dados tabulares, textos "
        "e imagens coloridas.",
    )
    add_paragraph(
        doc,
        "As bases definidas na primeira entrega foram mantidas: Dry Bean Dataset, Twitter US Airline Sentiment e "
        "Fruits-360 Dataset. Até o momento, estima-se que aproximadamente 60% a 70% do trabalho esteja desenvolvido.",
    )

    add_heading(doc, "2. Atividades já desenvolvidas", 1)
    add_paragraph(
        doc,
        "Foi criada a estrutura principal do projeto em Python, organizada em pastas para dados, modelos, resultados, "
        "códigos-fonte, aplicação e relatório. A estrutura facilita a execução dos experimentos e a apresentação acadêmica.",
    )
    add_bullets(
        doc,
        [
            "Implementação do carregamento e preparação dos dados.",
            "Pré-processamento da base tabular Dry Bean e da base textual Twitter US Airline Sentiment.",
            "Preparação do carregamento da base de imagens Fruits-360.",
            "Treinamento com Random Forest, MLPClassifier e redes Keras/TensorFlow.",
            "Geração de métricas, matrizes de confusão, gráficos e salvamento de modelos.",
            "Criação de protótipo em Streamlit com menu lateral e múltiplas páginas.",
        ],
    )

    add_heading(doc, "3. Protótipo da aplicação", 1)
    add_paragraph(
        doc,
        "Foi desenvolvido um protótipo inicial em Streamlit com páginas para apresentação do projeto, descrição das bases, "
        "classificação de sentimento, classificação Dry Bean, resultados dos experimentos, matrizes de confusão, gráficos "
        "das redes neurais e informações gerais sobre o projeto.",
    )
    add_paragraph(doc, "O protótipo já foi executado localmente com sucesso pelo endereço localhost:8501.")

    add_heading(doc, "4. Resultados parciais obtidos", 1)
    add_paragraph(
        doc,
        "Até o momento, foram executados treinamentos para as bases Dry Bean Dataset e Twitter US Airline Sentiment. "
        "Os resultados ainda são parciais, pois a base Fruits-360 ainda precisa ser treinada e consolidada.",
    )
    add_results_table(doc)

    add_heading(doc, "4.1 Dry Bean Dataset", 2)
    add_paragraph(
        doc,
        "Na base Dry Bean, foram testados modelos Random Forest, MLP com scikit-learn e uma rede densa com Keras/TensorFlow. "
        "O melhor resultado parcial foi obtido pelo modelo MLP scikit-learn simples, com accuracy aproximada de 0,9247 "
        "e F1-score aproximado de 0,9246.",
    )
    add_paragraph(
        doc,
        "Entre os modelos Random Forest, a melhor configuração parcial utilizou n_estimators=300 e max_depth=20, "
        "com accuracy aproximada de 0,9214 e F1-score aproximado de 0,9213.",
    )

    add_heading(doc, "4.2 Twitter US Airline Sentiment", 2)
    add_paragraph(
        doc,
        "Na base textual, foram aplicadas limpeza dos textos, vetorização com TF-IDF e treinamento de Random Forest, "
        "MLP scikit-learn e rede densa Keras. O melhor resultado parcial foi obtido pela MLP scikit-learn simples, "
        "com accuracy aproximada de 0,8064 e F1-score aproximado de 0,7983.",
    )
    add_paragraph(
        doc,
        "A rede densa Keras apresentou resultado competitivo, mas ainda abaixo da melhor MLP scikit-learn. "
        "A base textual é em inglês, portanto a demonstração do protótipo deve utilizar frases em inglês para melhor coerência.",
    )

    add_heading(doc, "5. Atividades que ainda serão desenvolvidas", 1)
    add_bullets(
        doc,
        [
            "Baixar/importar e organizar completamente a base Fruits-360.",
            "Treinar Random Forest com três configurações para imagens vetorizadas.",
            "Treinar MLP scikit-learn com imagens vetorizadas.",
            "Treinar CNN com Keras/TensorFlow para Fruits-360.",
            "Salvar histórico da CNN e gerar gráficos de accuracy e loss por época.",
            "Gerar a matriz de confusão do melhor modelo de imagens.",
            "Consolidar gráficos comparativos finais entre todos os modelos e datasets.",
            "Revisar o protótipo Streamlit e finalizar a análise comparativa do relatório final.",
        ],
    )

    add_heading(doc, "6. Dificuldades encontradas", 1)
    add_paragraph(
        doc,
        "Uma dificuldade inicial foi a organização dos datasets, pois cada base possui uma forma diferente de disponibilização. "
        "A base Dry Bean pôde ser importada pela biblioteca ucimlrepo, enquanto as bases do Kaggle exigem download via "
        "kagglehub ou organização manual dos arquivos.",
    )
    add_paragraph(
        doc,
        "Também foi necessário ajustar os caminhos de importação dos scripts Python para permitir a execução direta pelo terminal. "
        "Além disso, o TensorFlow em Windows nativo não utiliza GPU nas versões mais recentes, o que pode aumentar o tempo de "
        "treinamento das redes neurais, especialmente na base Fruits-360.",
    )
    add_paragraph(
        doc,
        "A base Fruits-360 é grande e pode exigir vários GB de armazenamento e maior tempo de processamento. Por isso, está "
        "prevista a execução com subconjunto reduzido de classes e imagens por classe.",
    )

    add_heading(doc, "7. Situação atual do projeto", 1)
    add_paragraph(
        doc,
        "No momento, o projeto possui estrutura organizada, scripts de treinamento implementados, dois datasets treinados "
        "parcialmente, modelos salvos, métricas geradas e interface Streamlit funcional.",
    )
    add_paragraph(
        doc,
        "O trabalho ainda não está finalizado, pois falta principalmente concluir a execução da base Fruits-360, consolidar "
        "os gráficos finais, revisar a interpretação dos resultados e finalizar o relatório final.",
    )

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Relatório de andamento - Trabalho 2")
    style_run(run, 9, False, MUTED)

    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build_document()

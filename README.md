Markdown
# Análisis de Opiniones Universitarias (NLP)

Script en Python (`analisis_nlp.py`) para explorar, limpiar, lematizar, extraer términos clave mediante TF-IDF (`ngram_range=(1, 2)`) y analizar la polaridad por reglas/léxico a partir de `dataset_opiniones.csv`.

## Requisitos e instalación

1. Clona o abre el repositorio en **GitHub Codespaces** (o en tu entorno local con Python 3.10+).
2. Instala las dependencias necesarias:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn spacy
Descarga el modelo de lenguaje en español de spaCy:

Bash
python -m spacy download es_core_news_sm
Ejecución
Asegúrate de que dataset_opiniones.csv esté en el mismo directorio que analisis_nlp.py y ejecuta:

Bash
python analisis_nlp.py
Archivos generados
Al finalizar la ejecución, el script muestra en consola la exploración inicial, ejemplos de limpieza/lematización, exactitud, matriz de confusión y errores de clasificación, y genera las siguientes imágenes:

grafico_top15_negativos.png: Top 15 términos y bigramas (TF-IDF) en comentarios negativos.

grafico_tfidf_por_area.png: Top 7 términos y bigramas (TF-IDF) por área.

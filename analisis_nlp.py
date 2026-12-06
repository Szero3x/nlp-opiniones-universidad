import re
import string
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

nlp = spacy.load("es_core_news_sm", disable=["parser", "ner"])

# 1. EXPLORACIÓN INICIAL
df = pd.read_csv("dataset_opiniones.csv")

print("=== 1. EXPLORACIÓN INICIAL ===")
print("Dimensiones (filas, columnas):", df.shape)
print("\nValores vacíos / nulos por columna:")
print(df.isnull().sum())

print("\nComentarios por área:")
print(df["area"].value_counts())

print("\nComentarios por polaridad de referencia:")
print(df["polaridad_referencia"].value_counts())

print("\nCruce Área vs Polaridad:")
print(pd.crosstab(df["area"], df["polaridad_referencia"], margins=True))

promedio_palabras = df["comentario"].astype(str).apply(lambda x: len(x.split())).mean()
print(f"\nPromedio de palabras por comentario: {promedio_palabras:.2f}")

# 2. LIMPIEZA Y LEMATIZACIÓN
stopwords_es = set(nlp.Defaults.stop_words) | {
    "si", "mas", "más", "tambien", "también", "solo", "sólo", "asi", "así"
}

def limpiar_y_lematizar(texto: str) -> str:
    texto = str(texto).lower()
    texto = re.sub(r"https?://\S+|www\.\S+", " ", texto)
    texto = re.sub(r"\d+", " ", texto)
    texto = texto.translate(str.maketrans("", "", string.punctuation + "¡¿«»“”"))
    texto = re.sub(r"[^a-záéíóúüñ\s]", " ", texto)

    doc = nlp(texto)
    tokens = []
    for token in doc:
        lemma = token.lemma_.lower().strip()
        if lemma and len(lemma) > 1 and lemma not in stopwords_es and not token.is_space:
            tokens.append(lemma)
    return " ".join(tokens)

df["texto_limpio"] = df["comentario"].apply(limpiar_y_lematizar)

print("\n=== 2. COMPARACIÓN DE 5 COMENTARIOS (ORIGINAL VS LIMPIO) ===")
print(df[["id", "comentario", "texto_limpio"]].head(5).to_string(index=False))

# 3. EXTRACCIÓN DE PALABRAS CLAVE (TF-IDF)
sns.set_theme(style="whitegrid")

df_neg = df[df["polaridad_referencia"].str.lower() == "negativa"]
vec_neg = TfidfVectorizer(ngram_range=(1, 2))
X_neg = vec_neg.fit_transform(df_neg["texto_limpio"])

scores_neg = np.asarray(X_neg.mean(axis=0)).ravel()
terms_neg = np.array(vec_neg.get_feature_names_out())
top15_idx = scores_neg.argsort()[::-1][:15]

plt.figure(figsize=(10, 6))
sns.barplot(x=scores_neg[top15_idx], y=terms_neg[top15_idx], color="#c0392b")
plt.title("Top 15 Términos y Bigramas en Comentarios Negativos (TF-IDF)")
plt.xlabel("TF-IDF Promedio")
plt.ylabel("Término / Bigrama")
plt.tight_layout()
plt.savefig("grafico_top15_negativos.png", dpi=200)
plt.close()

areas = df["area"].unique()
fig, axes = plt.subplots(len(areas), 1, figsize=(9, 3.2 * len(areas)))
if len(areas) == 1:
    axes = [axes]

for ax, area in zip(axes, areas):
    subset = df[df["area"] == area]["texto_limpio"]
    vec_area = TfidfVectorizer(ngram_range=(1, 2))
    X_area = vec_area.fit_transform(subset)
    sc = np.asarray(X_area.mean(axis=0)).ravel()
    tm = np.array(vec_area.get_feature_names_out())
    idx_top = sc.argsort()[::-1][:7]

    sns.barplot(x=sc[idx_top], y=tm[idx_top], ax=ax, color="#2980b9")
    ax.set_title(f"Área: {area}")
    ax.set_xlabel("TF-IDF Promedio")
    ax.set_ylabel("")

plt.tight_layout()
plt.savefig("grafico_tfidf_por_area.png", dpi=200)
plt.close()

print("\n=== 3. EXTRACCIÓN DE PALABRAS CLAVE (TF-IDF) ===")
print("Imágenes guardadas: grafico_top15_negativos.png y grafico_tfidf_por_area.png")

# 4. ANÁLISIS DE SENTIMIENTO POR REGLAS / LÉXICO
lex_positivo = {
    "excelente", "bueno", "buena", "claridad", "prácticos", "practicos",
    "rápido", "rapido", "amable", "puntuales", "cumple", "actualizados",
    "acceso", "útil", "util", "fácil", "facil", "eficiente", "cómodas",
    "silenciosas", "paciencia", "dinámicas", "mejorar"
}

lex_negativo = {
    "cae", "frustrante", "funcionan", "falta", "faltan", "entiendo",
    "demasiado", "responde", "nadie", "esperando", "lento", "lenta",
    "malo", "mala", "error", "errores", "falla", "fallan", "difícil",
    "dificil", "pésimo", "pesimo", "pésima", "pesima", "caro", "caros",
    "altos", "sucio", "sucia", "desactualizado", "saturada", "saturado",
    "problemas", "problema", "demora", "deterioradas", "incómodas",
    "ruido", "confusas", "contradictorias", "imposible"
}

negaciones = {"no", "ni", "tampoco", "sin", "nunca", "jamás", "jamas"}

def analizar_sentimiento_reglas(texto: str) -> str:
    tokens = re.findall(r"[a-záéíóúüñ]+", str(texto).lower())
    puntaje = 0
    for i, tok in enumerate(tokens):
        ventana = set(tokens[max(0, i - 2):i])
        hay_negacion = len(ventana & negaciones) > 0
        if tok in lex_positivo:
            puntaje += -1 if hay_negacion else 1
        elif tok in lex_negativo:
            puntaje += 1 if hay_negacion else -1

    if puntaje > 0:
        return "Positiva"
    elif puntaje < 0:
        return "Negativa"
    return "Neutra"

df["polaridad_predicha"] = df["comentario"].apply(analizar_sentimiento_reglas)

exactitud = (df["polaridad_predicha"] == df["polaridad_referencia"]).mean()
print("\n=== 4. ANÁLISIS DE SENTIMIENTO POR REGLAS / LÉXICO ===")
print(f"Exactitud vs polaridad_referencia: {exactitud:.2%}")
print("\nMatriz de comparación (Referencia vs Predicha):")
print(pd.crosstab(df["polaridad_referencia"], df["polaridad_predicha"], margins=True))

errores = df[df["polaridad_predicha"] != df["polaridad_referencia"]]
print(f"\nTotal de errores: {len(errores)}")
print("\nEjemplos de errores para analizar (elige 3):")
for _, fila in errores.head(8).iterrows():
    print(f"- ID {fila['id']} | Área: {fila['area']} | Ref: {fila['polaridad_referencia']} -> Pred: {fila['polaridad_predicha']}")
    print(f"  Texto: {fila['comentario']}")
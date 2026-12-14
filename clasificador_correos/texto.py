"""Clasificación de mensajes de correo a partir de su TEXTO (Python 3.12-3.15).

El usuario escribe el mensaje y el programa extrae los rasgos por sí solo:
  * rasgos de las palabras: TF-IDF con unigramas y bigramas (scikit-learn);
  * rasgos numéricos del texto: longitud, mayúsculas, signos, enlaces, etc.

Se entrenan dos algoritmos con los mismos rasgos y se comparan:
  * Naive Bayes multinomial;
  * regresión logística.
Si el mensaje es ham, su importancia se calcula con reglas propias (el dataset
no trae esa etiqueta).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler

SEMILLA = 42
CLASES = ("ham", "spam")
IMPORTANCIAS = ("poco importante", "importante", "muy importante")
MAX_CARACTERES = 5000
CARPETA_DATOS = Path(__file__).resolve().parent / "datos" / "texto"

NOMBRE_NB = "Naive Bayes"
NOMBRE_LR = "Regresión logística"


def normalizar(texto: str) -> str:
    """Minúsculas y sin tildes: 'Obtén' -> 'obten'."""
    sin_tildes = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in sin_tildes if not unicodedata.combining(c)).lower()


# ---------------------------------------------------------------- Datos ----

def _leer(ruta: Path) -> pd.DataFrame:
    datos = pd.read_csv(ruta, skipinitialspace=True, encoding="utf-8-sig", dtype="string")
    datos.columns = [c.strip().lower() for c in datos.columns]
    faltan = [c for c in ("mensaje", "tipo") if c not in datos.columns]
    if faltan:
        raise ValueError(f"{ruta.name}: faltan las columnas {', '.join(faltan)}.")
    datos = datos[["mensaje", "tipo"]].dropna()
    datos["mensaje"] = datos["mensaje"].str.strip()
    datos["tipo"] = datos["tipo"].str.strip().str.lower()
    datos = datos[datos["mensaje"] != ""]
    invalidas = ~datos["tipo"].isin(CLASES)
    if invalidas.any():
        raise ValueError(f"{ruta.name}: la columna 'tipo' solo admite 'ham' o 'spam'.")
    return datos.reset_index(drop=True)


def cargar_texto(carpeta: Path = CARPETA_DATOS) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Lee train.csv y test.csv y los limpia. Devuelve (train, test, resumen).

    Limpieza: quita duplicados, quita los textos con etiquetas contradictorias
    y quita del test lo que ya está en el entrenamiento (evita copiar la respuesta).
    """
    train, test = _leer(carpeta / "train.csv"), _leer(carpeta / "test.csv")
    resumen = {"train_original": len(train), "test_original": len(test)}

    for d in (train, test):
        d["clave"] = d["mensaje"].map(normalizar)
    etiquetas = train.groupby("clave")["tipo"].nunique()
    contradictorios = set(etiquetas[etiquetas > 1].index)
    resumen["contradictorios"] = len(contradictorios)
    train = train[~train["clave"].isin(contradictorios)]
    resumen["duplicados_train"] = int(train["clave"].duplicated().sum())
    train = train.drop_duplicates("clave")
    test = test.drop_duplicates("clave")
    repetidos = test["clave"].isin(set(train["clave"]))
    resumen["test_repetidos_en_train"] = int(repetidos.sum())
    test = test[~repetidos]

    train = train.drop(columns="clave").reset_index(drop=True)
    test = test.drop(columns="clave").reset_index(drop=True)
    resumen["train"], resumen["test"] = len(train), len(test)
    if train["tipo"].nunique() < 2 or test["tipo"].nunique() < 2:
        raise ValueError("Hacen falta correos spam y ham tanto en train como en test.")
    return train, test, resumen


# --------------------------------------------------------------- Rasgos ----

PALABRAS_COMERCIALES = frozenset(normalizar(p) for p in (
    "gratis gana ganar descuento descuentos oferta ofertas premio premios clic dinero "
    "descarga descarga sorteo concurso obten invierte millonario exclusivo exclusiva "
    "promocion cupon bono regalo ganancias ingresos rebajas credito prestamo "
    "suplemento pastillas peso comision comisiones afiliados").split())

RASGOS = {
    "n_palabras": "Número de palabras",
    "n_caracteres": "Número de caracteres",
    "long_media_palabra": "Longitud media de las palabras",
    "exclamaciones": "Signos de exclamación",
    "interrogaciones": "Signos de interrogación",
    "prop_mayusculas": "Proporción de letras mayúsculas",
    "digitos": "Dígitos",
    "simbolos_dinero": "Símbolos de dinero ($ % €)",
    "enlaces": "Enlaces o direcciones de correo",
    "palabras_comerciales": "Palabras comerciales",
}


def _rasgos_de(texto: str) -> list[float]:
    palabras = re.findall(r"\w+", texto)
    letras = [c for c in texto if c.isalpha()]
    return [
        len(palabras),
        len(texto),
        float(np.mean([len(p) for p in palabras])) if palabras else 0.0,
        max(texto.count("!"), texto.count("¡")),
        max(texto.count("?"), texto.count("¿")),
        sum(c.isupper() for c in letras) / len(letras) if letras else 0.0,
        sum(c.isdigit() for c in texto),
        sum(texto.count(s) for s in "$%€"),
        len(re.findall(r"https?://|www\.|\S+@\S+\.\S+", texto)),
        sum(normalizar(p) in PALABRAS_COMERCIALES for p in palabras),
    ]


def extraer_rasgos(textos) -> np.ndarray:
    """Matriz (n_textos, 10) con los rasgos numéricos de cada texto."""
    return np.array([_rasgos_de(str(t)) for t in textos], dtype=float).reshape(-1, len(RASGOS))


# ----------------------------------------------------------- Importancia ----

# Reglas propias (supuestos del proyecto, no datos reales). Se aplican al texto
# sin tildes y en minúsculas; el primer nivel que coincida decide.
REGLAS_MUY_IMPORTANTE = (
    r"\burgent", r"\bvence", r"\bvencid", r"\bpendiente", r"\bcontrato", r"\bconfidencialidad",
    r"\bfirm", r"\bnda\b", r"\bmedic", r"\bresultados?\b", r"\breclamo", r"\bqueja",
    r"\brechazad", r"\bdenegad", r"\bproblema", r"\bayuda\b",
)
REGLAS_IMPORTANTE = (
    r"\bcita", r"\breunion", r"\breserv", r"\bvuelo", r"\bpedido", r"\benvi", r"\bfactura",
    r"\bcuenta", r"\bpago", r"\bsolicitud", r"\bconfirm", r"\basistencia", r"\bbanco",
    r"\bentrevista", r"\bpostulacion", r"\btarea", r"\bdocumento", r"\badjunto", r"\bcredito",
    r"\bseguro", r"\bgarantia", r"\bmembresia", r"\bsuscripcion", r"\bpaquete", r"\bentreg",
)


def importancia(texto: str) -> tuple[str, list[str]]:
    """Nivel de importancia de un mensaje ham y las palabras que lo decidieron."""
    limpio = normalizar(texto)
    for nivel, reglas in (("muy importante", REGLAS_MUY_IMPORTANTE), ("importante", REGLAS_IMPORTANTE)):
        coincidencias = []
        for regla in reglas:
            hallazgo = re.search(regla + r"\w*", limpio)
            if hallazgo:
                coincidencias.append(hallazgo.group(0))
        if coincidencias:
            return nivel, coincidencias
    return "poco importante", []


# -------------------------------------------------------------- Modelos ----

def construir_modelo(algoritmo: str) -> Pipeline:
    """Pipeline completo: rasgos del texto -> clasificador."""
    rasgos = ColumnTransformer([
        ("palabras", TfidfVectorizer(strip_accents="unicode", lowercase=True,
                                     ngram_range=(1, 2), sublinear_tf=True), "mensaje"),
        ("numericos", make_pipeline(FunctionTransformer(extraer_rasgos), MinMaxScaler(clip=True)),
         "mensaje"),
    ])
    if algoritmo == NOMBRE_NB:
        clasificador = MultinomialNB()
    elif algoritmo == NOMBRE_LR:
        clasificador = LogisticRegression(max_iter=1000, random_state=SEMILLA)
    else:
        raise ValueError(f"Algoritmo desconocido: {algoritmo}")
    return Pipeline([("rasgos", rasgos), ("clasificador", clasificador)])


def _como_tabla(textos) -> pd.DataFrame:
    return pd.DataFrame({"mensaje": list(textos)})


@dataclass
class Analizador:
    modelos: dict[str, Pipeline]
    principal: str
    informe: dict

    @classmethod
    def entrenar(cls, train: pd.DataFrame, test: pd.DataFrame, resumen_datos: dict) -> "Analizador":
        validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
        modelos, informe = {}, {"datos": resumen_datos, "modelos": {}}
        for nombre in (NOMBRE_NB, NOMBRE_LR):
            modelo = construir_modelo(nombre)
            # Validación cruzada: el ajuste se repite dentro de cada partición.
            puntajes = cross_val_score(modelo, train[["mensaje"]], train["tipo"],
                                       cv=validacion, scoring="accuracy")
            modelo.fit(train[["mensaje"]], train["tipo"])
            predichas = modelo.predict(test[["mensaje"]])
            informe["modelos"][nombre] = {
                "validacion_media": float(puntajes.mean()),
                "validacion_desv": float(puntajes.std()),
                "exactitud_prueba": float(accuracy_score(test["tipo"], predichas)),
                "clases": list(CLASES),
                "reporte": classification_report(test["tipo"], predichas, labels=list(CLASES),
                                                 output_dict=True, zero_division=0),
                "matriz": confusion_matrix(test["tipo"], predichas, labels=list(CLASES)).tolist(),
            }
            modelos[nombre] = modelo
        # El modelo principal se elige con la validación cruzada, no con el test.
        principal = max(informe["modelos"], key=lambda n: informe["modelos"][n]["validacion_media"])
        informe["principal"] = principal
        ham_prueba = test.loc[test["tipo"] == "ham", "mensaje"]
        niveles = pd.Series([importancia(m)[0] for m in ham_prueba])
        informe["importancia_ham_prueba"] = {n: int((niveles == n).sum()) for n in IMPORTANCIAS}
        return cls(modelos, principal, informe)

    def _palabras_influyentes(self, tabla: pd.DataFrame, cuantas: int = 5) -> dict:
        """Palabras del mensaje que más empujan hacia spam o hacia ham (regresión logística)."""
        modelo = self.modelos[NOMBRE_LR]
        rasgos, clasificador = modelo.named_steps["rasgos"], modelo.named_steps["clasificador"]
        vectorizador = rasgos.named_transformers_["palabras"]
        nombres = vectorizador.get_feature_names_out()
        x = rasgos.transform(tabla)
        x = x.toarray() if sparse.issparse(x) else np.asarray(x)
        aporte = x[0, :len(nombres)] * clasificador.coef_[0, :len(nombres)]
        orden = np.argsort(aporte)
        spam = [str(nombres[i]) for i in orden[::-1][:cuantas] if aporte[i] > 0]
        ham = [str(nombres[i]) for i in orden[:cuantas] if aporte[i] < 0]
        return {"spam": spam, "ham": ham}

    def analizar(self, texto: str) -> dict:
        texto = (texto or "").strip()
        if not texto:
            raise ValueError("Escribe el texto del correo.")
        if len(texto) > MAX_CARACTERES:
            raise ValueError(f"El texto es demasiado largo (máximo {MAX_CARACTERES} caracteres).")
        tabla = _como_tabla([texto])
        predicciones = []
        for nombre, modelo in self.modelos.items():
            prob = modelo.predict_proba(tabla)[0]
            prob_spam = float(prob[list(modelo.classes_).index("spam")])
            predicciones.append({"nombre": nombre, "prediccion": "spam" if prob_spam >= 0.5 else "ham",
                                 "prob_spam": prob_spam})
        resultado = next(p["prediccion"] for p in predicciones if p["nombre"] == self.principal)
        nivel, coincidencias = importancia(texto) if resultado == "ham" else (None, [])
        valores = extraer_rasgos([texto])[0]
        return {
            "texto": texto,
            "resultado": resultado,
            "importancia": nivel,
            "coincidencias_importancia": coincidencias,
            "modelo_principal": self.principal,
            "modelos": predicciones,
            "rasgos": [{"nombre": n, "descripcion": d, "valor": round(float(v), 3)}
                       for (n, d), v in zip(RASGOS.items(), valores)],
            "palabras": self._palabras_influyentes(tabla),
        }


def preparar(carpeta: Path = CARPETA_DATOS) -> Analizador:
    train, test, resumen = cargar_texto(carpeta)
    return Analizador.entrenar(train, test, resumen)

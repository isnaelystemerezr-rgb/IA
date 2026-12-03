#!/usr/bin/env python3
"""Clasificador de correos en cascada, sin interfaz gráfica (Python 3.12–3.15).

Instalación: python -m pip install -r requirements.txt
Uso:         python clasificador_correos.py
Opciones:    python clasificador_correos.py --help

La primera ejecución crea datos/correos.csv con 5000 ejemplos sintéticos.
Las siguientes leen ese CSV. La opción 2 imprime las matrices y guarda sus PNG.
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")  # Renderiza a archivo incluso en máquinas sin pantalla.
from matplotlib import pyplot as plt

SEMILLA = 42
CLASES = ("ham", "spam")
IMPORTANCIAS = ("poco importante", "importante", "muy importante")


@dataclass(frozen=True)
class Rasgo:
    descripcion: str
    minimo: int
    maximo: int
    entero: bool = True

    @property
    def formato(self) -> str:
        tipo = "entero" if self.entero else "número"
        return f"{tipo} entre {self.minimo} y {self.maximo}"


# El CSV, los modelos y el formulario comparten los mismos rasgos y límites.
RASGOS = {
    "frecuencia_palabras_clave": Rasgo("Palabras clave (% del total de palabras)", 0, 100, False),
    "exclamaciones": Rasgo("Cantidad de signos de exclamación", 0, 50),
    "longitud_palabras": Rasgo("Longitud del correo en palabras", 1, 5000),
    "enlaces": Rasgo("Cantidad de enlaces", 0, 50),
    "dominio_sospechoso": Rasgo("Dominio sospechoso (0 = no, 1 = sí)", 0, 1),
}
COLUMNAS = list(RASGOS)


def generar_datos(n: int = 5000, semilla: int = SEMILLA) -> pd.DataFrame:
    """Muestrea perfiles solapados; ningún rasgo fija por sí solo la etiqueta."""
    rng = np.random.default_rng(semilla)
    perfiles = pd.DataFrame(
        [
            (0.32, 0.080, 2.8, 115, 2.7, 0.55),  # spam
            (0.29, 0.032, 0.7,  65, 0.8, 0.05),  # ham poco importante
            (0.25, 0.020, 0.8, 170, 1.2, 0.04),  # ham importante
            (0.14, 0.028, 1.7, 310, 1.8, 0.05),  # ham muy importante
        ],
        index=("spam", *IMPORTANCIAS),
        columns=("peso", "tasa_claves", "media_excl", "mediana_palabras", "media_enlaces", "p_dominio"),
    )
    etiqueta = rng.choice(perfiles.index, size=n, p=perfiles["peso"])
    p = perfiles.loc[etiqueta]
    longitud = np.rint(rng.lognormal(np.log(p["mediana_palabras"]), 0.72)).astype(int)
    longitud = longitud.clip(1, RASGOS["longitud_palabras"].maximo)

    # La tasa de palabras comerciales varía incluso dentro de cada clase.
    tasa = rng.beta(55 * p["tasa_claves"], 55 * (1 - p["tasa_claves"]))
    palabras_clave = rng.binomial(longitud, tasa)
    return pd.DataFrame({
        "frecuencia_palabras_clave": np.round(100 * palabras_clave / longitud, 3),
        "exclamaciones": rng.poisson(p["media_excl"]).clip(0, RASGOS["exclamaciones"].maximo),
        "longitud_palabras": longitud,
        "enlaces": rng.poisson(p["media_enlaces"]).clip(0, RASGOS["enlaces"].maximo),
        "dominio_sospechoso": rng.binomial(1, p["p_dominio"]),
        "clase": np.where(etiqueta == "spam", "spam", "ham"),
        "importancia": pd.Series(etiqueta, dtype="string").mask(etiqueta == "spam"),
    })


def describir_filas(erroneas: pd.Series, maximo: int = 5) -> str:
    """Enumera las primeras etiquetas de índice marcadas como erróneas."""
    filas = erroneas.index[erroneas].tolist()
    lista = ", ".join(map(str, filas[:maximo]))
    resto = f" y {len(filas) - maximo} más" if len(filas) > maximo else ""
    return f" Filas: {lista}{resto}."


def convertir_rasgo(nombre: str, valores: pd.Series, indicar_filas: bool = True) -> pd.Series:
    """Conversión y validación común al lector de CSV y a la entrada manual."""
    regla = RASGOS[nombre]
    numeros = pd.to_numeric(valores, errors="coerce")
    validos = numeros.between(regla.minimo, regla.maximo)  # excluye infinitos
    if regla.entero:
        validos &= numeros.eq(np.floor(numeros))
    erroneas = ~validos.fillna(False).astype(bool)  # también rechaza vacíos y NaN
    if erroneas.any():
        filas = describir_filas(erroneas) if indicar_filas else ""
        raise ValueError(f"'{nombre}': se esperaba un {regla.formato}.{filas}")
    return numeros.astype(int if regla.entero else float)


def validar_datos(datos: pd.DataFrame) -> pd.DataFrame:
    columnas = [*COLUMNAS, "clase", "importancia"]
    faltan = [c for c in columnas if c not in datos]
    if faltan:
        raise ValueError(f"Faltan columnas: {', '.join(faltan)}.")
    limpio = datos[columnas].copy()
    for nombre in COLUMNAS:
        limpio[nombre] = convertir_rasgo(nombre, limpio[nombre])
    clase_invalida = ~limpio["clase"].isin(CLASES)
    if clase_invalida.any():
        raise ValueError("La columna 'clase' solo admite 'ham' o 'spam'."
                         + describir_filas(clase_invalida))
    ham = limpio["clase"].eq("ham")
    ham_sin_importancia = ham & ~limpio["importancia"].isin(IMPORTANCIAS)
    if ham_sin_importancia.any():
        raise ValueError(f"Cada ham necesita una importancia: {', '.join(IMPORTANCIAS)}."
                         + describir_filas(ham_sin_importancia))
    spam_con_importancia = ~ham & limpio["importancia"].notna()
    if spam_con_importancia.any():
        raise ValueError("La importancia debe quedar vacía en los correos spam."
                         + describir_filas(spam_con_importancia))
    return limpio


def cargar_datos(ruta: Path) -> pd.DataFrame:
    if not ruta.exists():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        generar_datos().to_csv(ruta, index=False, mode="x", encoding="utf-8")
        print(f"CSV sintético creado: {ruta}")
    datos = pd.read_csv(ruta, dtype="string", encoding="utf-8")
    # Numera las filas como las líneas del archivo (la 1 es la cabecera), para
    # que los mensajes de validación señalen directamente la línea errónea.
    datos.index = pd.RangeIndex(2, len(datos) + 2)
    return validar_datos(datos)


def separar_datos(datos: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Los cuatro estratos preservan tanto spam/ham como las clases de importancia.
    estrato = datos["importancia"].fillna("spam")
    cantidades = estrato.value_counts().reindex(("spam", *IMPORTANCIAS), fill_value=0)
    if (cantidades < 4).any():
        raise ValueError("Se necesitan al menos 4 correos de cada clase final para el reparto 70/30.")
    entrenamiento, prueba = train_test_split(
        datos, test_size=0.30, random_state=SEMILLA, stratify=estrato,
    )
    return entrenamiento, prueba


@dataclass
class Cascada:
    filtro: Pipeline
    importancia: Pipeline

    @classmethod
    def entrenar(cls, entrenamiento: pd.DataFrame) -> "Cascada":
        ham = entrenamiento.loc[entrenamiento["clase"] == "ham"]
        # Escalas muy dispares (palabras frente a 0/1). Cada escalador se ajusta
        # solo con las filas de entrenamiento que corresponden a su modelo.
        filtro = make_pipeline(StandardScaler(), GaussianNB())
        importancia = make_pipeline(StandardScaler(), GaussianNB())
        filtro.fit(entrenamiento[COLUMNAS], entrenamiento["clase"])
        importancia.fit(ham[COLUMNAS], ham["importancia"])
        return cls(filtro, importancia)

    def predecir(self, correos: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve (ruta spam/ham, etiqueta final) conservando el orden de entrada."""
        x = correos[COLUMNAS]
        ruta = self.filtro.predict(x)
        final = ruta.astype(object)  # admite etiquetas de distinta longitud
        pasan = ruta == "ham"
        if pasan.any():
            final[pasan] = self.importancia.predict(x.loc[pasan])
        return ruta, final


@dataclass
class ResultadoEtapa:
    titulo: str
    clases: tuple[str, ...]
    reales: pd.Series
    predichas: np.ndarray


def evaluar(modelo: Cascada, prueba: pd.DataFrame) -> tuple[list[ResultadoEtapa], float]:
    ruta, final = modelo.predecir(prueba)
    # Diagnóstico aislado de etapa 2: aquí se usa el ham REAL, no el que pasó
    # el filtro. La exactitud final, en cambio, incluye los errores de enrutado.
    ham = prueba.loc[prueba["clase"] == "ham"]
    etapas = [
        ResultadoEtapa("Etapa 1 · Spam/ham (toda la prueba)", CLASES, prueba["clase"], ruta),
        ResultadoEtapa("Etapa 2 · Importancia (ham reales de prueba)", IMPORTANCIAS,
                       ham["importancia"], modelo.importancia.predict(ham[COLUMNAS])),
    ]
    exactitud = accuracy_score(prueba["importancia"].fillna("spam"), final)
    return etapas, exactitud


def mostrar_metricas(etapas: list[ResultadoEtapa], exactitud: float) -> None:
    print("\nprecision = precisión | recall = exhaustividad | f1-score = F1 | support = casos reales")
    for e in etapas:
        print(f"\n{e.titulo} · n = {len(e.reales)}")
        print(classification_report(e.reales, e.predichas, labels=e.clases, digits=3, zero_division=0))
    print(f"Exactitud de la cascada completa (spam o importancia correcta): {exactitud:.1%}")


def mostrar_matrices(etapas: list[ResultadoEtapa], carpeta: Path) -> None:
    for i, e in enumerate(etapas, start=1):
        matriz = confusion_matrix(e.reales, e.predichas, labels=e.clases)
        print(f"\n{e.titulo} · filas: etiqueta real; columnas: predicción")
        print(pd.DataFrame(matriz, index=e.clases, columns=e.clases).to_string())

        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        try:
            ConfusionMatrixDisplay(matriz, display_labels=e.clases).plot(
                ax=ax, cmap="Blues", colorbar=False, values_format="d",
            )
            ax.set(title=e.titulo, xlabel="Predicción", ylabel="Etiqueta real")
            carpeta.mkdir(parents=True, exist_ok=True)
            archivo = carpeta / f"etapa_{i}.png"
            fig.savefig(archivo, dpi=150)
            print(f"Imagen guardada: {archivo}")
        except OSError as error:
            print(f"No se pudo guardar la imagen: {error}", file=sys.stderr)
        finally:
            plt.close(fig)


def leer_correo() -> pd.DataFrame:
    print("\nIntroduce los cinco rasgos. En el campo decimal puedes usar coma o punto;"
          " los enteros van sin separadores de miles (1000, no 1.000).")
    fila = {}
    for nombre, regla in RASGOS.items():
        while True:
            texto = input(f"{regla.descripcion} [{regla.formato}]: ").strip()
            try:
                # Sin esta comprobación, "1.000" (mil, a la española) pasaría como 1.
                if regla.entero and any(signo in texto for signo in ",."):
                    raise ValueError(f"'{nombre}': se esperaba un {regla.formato},"
                                     " sin puntos ni comas.")
                valor = pd.Series([texto.replace(",", ".")])
                fila[nombre] = convertir_rasgo(nombre, valor, indicar_filas=False).iloc[0]
                break
            except ValueError as error:
                print(f"Entrada no válida. {error}")
    return pd.DataFrame([fila], columns=COLUMNAS)


def menu(modelo: Cascada, prueba: pd.DataFrame, carpeta: Path) -> None:
    etapas, exactitud = evaluar(modelo, prueba)
    while True:
        print("\n1. Ver métricas\n2. Mostrar matrices de confusión\n3. Clasificar un correo\n4. Salir")
        opcion = input("Opción [1-4]: ").strip()
        if opcion == "1":
            mostrar_metricas(etapas, exactitud)
        elif opcion == "2":
            mostrar_matrices(etapas, carpeta)
        elif opcion == "3":
            ruta, final = modelo.predecir(leer_correo())
            resultado = "Spam" if ruta[0] == "spam" else f"Ham — {final[0]}"
            print(f"Resultado final: {resultado}")
        elif opcion == "4":
            print("Hasta pronto.")
            return
        else:
            print("Opción no válida. Elige un número del 1 al 4.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Clasificador de correos con dos GaussianNB en cascada.")
    parser.add_argument("--datos", type=Path, default=Path("datos/correos.csv"),
                        help="CSV que se lee o, si no existe, se genera (por defecto: datos/correos.csv)")
    parser.add_argument("--matrices", type=Path, default=Path("matrices"),
                        help="directorio para los dos PNG (por defecto: matrices)")
    args = parser.parse_args()
    try:
        datos = cargar_datos(args.datos)
        entrenamiento, prueba = separar_datos(datos)
        modelo = Cascada.entrenar(entrenamiento)
    except (ValueError, OSError) as error:
        print(f"No se pudo preparar el clasificador: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nPreparación cancelada.", file=sys.stderr)
        return 130
    print(f"Datos: {args.datos} · {len(datos)} correos · {len(entrenamiento)} de entrenamiento"
          f" / {len(prueba)} de prueba · semilla {SEMILLA}")
    try:
        menu(modelo, prueba, args.matrices)
    except (EOFError, KeyboardInterrupt):
        print("\nFin de la sesión.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Extensión opcional (no ejecutada): si se dispone del texto, separar primero
# los correos en entrenamiento y prueba. En cada etapa, ajustar un Pipeline
# con CountVectorizer (Bag of Words) o TfidfVectorizer usando solo sus textos de
# entrenamiento; en prueba y en producción se reutilizan vocabulario y pesos.
# En vez de densificar la matriz dispersa para GaussianNB, probar MultinomialNB
# y compararlo con LogisticRegression usando el mismo vectorizador y partición.
# Mantener el entrenamiento de importancia solo en ham, la puerta spam/ham y
# los informes por etapa y de extremo a extremo para comparar los modelos.

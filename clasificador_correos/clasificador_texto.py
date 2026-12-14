#!/usr/bin/env python3
"""Clasificador de correos por su texto, en consola (Python 3.12-3.15).

Uso:  python clasificador_texto.py
Los rasgos se extraen solos del texto que escribas; no hay que teclearlos.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")  # Dibuja a archivo, sin abrir ventanas.
from matplotlib import pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

import texto as nlp


def mostrar_metricas(informe: dict) -> None:
    datos = informe["datos"]
    print(f"\nDatos: {datos['train']} de entrenamiento y {datos['test']} de prueba "
          f"(se quitaron {datos['duplicados_train']} duplicados y {datos['contradictorios']} "
          "textos con etiquetas contradictorias).")
    print("\nComparación de algoritmos (exactitud)")
    print(f"{'Algoritmo':22s}{'Validación cruzada':>22s}{'Prueba':>10s}")
    for nombre, m in informe["modelos"].items():
        marca = "  <- principal" if nombre == informe["principal"] else ""
        print(f"{nombre:22s}{m['validacion_media']:>15.1%} ±{m['validacion_desv']:.1%}{m['exactitud_prueba']:>10.1%}{marca}")
    print("\nEl principal se elige con la validación cruzada (5 partes) sobre el entrenamiento;"
          " la prueba solo se usa para evaluar.")
    for nombre, m in informe["modelos"].items():
        print(f"\n{nombre} · prueba")
        print(f"{'clase':8s}{'precisión':>11s}{'recall':>9s}{'F1':>8s}{'casos':>8s}")
        for clase in m["clases"]:
            r = m["reporte"][clase]
            print(f"{clase:8s}{r['precision']:>11.3f}{r['recall']:>9.3f}{r['f1-score']:>8.3f}{int(r['support']):>8d}")
    print("\nImportancia de los ham de prueba (según las reglas propias, sin etiqueta real):")
    for nivel, n in informe["importancia_ham_prueba"].items():
        print(f"  {nivel}: {n}")


def mostrar_matrices(informe: dict, carpeta: Path) -> None:
    for nombre, m in informe["modelos"].items():
        print(f"\n{nombre} · filas: etiqueta real; columnas: predicción")
        print(pd.DataFrame(m["matriz"], index=m["clases"], columns=m["clases"]).to_string())
        fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
        try:
            ConfusionMatrixDisplay(pd.DataFrame(m["matriz"]).to_numpy(), display_labels=m["clases"]).plot(
                ax=ax, cmap="Blues", colorbar=False, values_format="d")
            ax.set(title=nombre, xlabel="Predicción", ylabel="Etiqueta real")
            carpeta.mkdir(parents=True, exist_ok=True)
            archivo = carpeta / f"texto_{'nb' if nombre == nlp.NOMBRE_NB else 'lr'}.png"
            fig.savefig(archivo, dpi=150)
            print(f"Imagen guardada: {archivo}")
        except OSError as error:
            print(f"No se pudo guardar la imagen: {error}", file=sys.stderr)
        finally:
            plt.close(fig)


def mostrar_analisis(a: nlp.Analizador, texto: str) -> None:
    r = a.analizar(texto)
    print("\nRasgos extraídos del texto:")
    for rasgo in r["rasgos"]:
        print(f"  {rasgo['descripcion']}: {rasgo['valor']:g}")
    print("\nPredicción de cada algoritmo:")
    for m in r["modelos"]:
        print(f"  {m['nombre']}: {m['prediccion']} (probabilidad de spam {m['prob_spam']:.1%})")
    if r["palabras"]["spam"]:
        print("Palabras que empujan hacia spam:", ", ".join(r["palabras"]["spam"]))
    if r["palabras"]["ham"]:
        print("Palabras que empujan hacia ham:", ", ".join(r["palabras"]["ham"]))
    final = "Spam" if r["resultado"] == "spam" else f"Ham — {r['importancia']}"
    print(f"\nResultado final: {final}")
    if r["coincidencias_importancia"]:
        print("Importancia decidida por:", ", ".join(r["coincidencias_importancia"]))


def leer_texto() -> str:
    print("\nEscribe el correo. Termina con una línea vacía.")
    lineas = []
    while True:
        linea = input("> " if not lineas else "  ")
        if not linea.strip():
            if lineas:
                return "\n".join(lineas)
            continue
        lineas.append(linea)


def menu(a: nlp.Analizador, carpeta: Path) -> None:
    while True:
        print("\n1. Ver métricas y comparar algoritmos\n2. Mostrar matrices de confusión"
              "\n3. Clasificar un correo escrito\n4. Salir")
        opcion = input("Opción [1-4]: ").strip()
        if opcion == "1":
            mostrar_metricas(a.informe)
        elif opcion == "2":
            mostrar_matrices(a.informe, carpeta)
        elif opcion == "3":
            try:
                mostrar_analisis(a, leer_texto())
            except ValueError as error:
                print(f"Entrada no válida. {error}")
        elif opcion == "4":
            print("Hasta pronto.")
            return
        else:
            print("Opción no válida. Elige un número del 1 al 4.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Clasificador de correos por texto (Naive Bayes y regresión logística).")
    parser.add_argument("--datos", type=Path, default=nlp.CARPETA_DATOS,
                        help="carpeta con train.csv y test.csv (por defecto: datos/texto)")
    parser.add_argument("--matrices", type=Path, default=Path("matrices"),
                        help="carpeta para las imágenes (por defecto: matrices)")
    args = parser.parse_args()
    try:
        analizador = nlp.preparar(args.datos)
    except (ValueError, OSError) as error:
        print(f"No se pudo preparar el clasificador: {error}", file=sys.stderr)
        return 1
    d = analizador.informe["datos"]
    print(f"Datos: {args.datos} · {d['train']} de entrenamiento / {d['test']} de prueba · semilla {nlp.SEMILLA}")
    try:
        menu(analizador, args.matrices)
    except (EOFError, KeyboardInterrupt):
        print("\nFin de la sesión.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

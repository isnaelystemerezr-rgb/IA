#!/usr/bin/env python3
"""Entrena los modelos y exporta sus parámetros a la interfaz (app_web/modelo.js).

Uso:  python exportar_app.py           (solo exporta)
      python exportar_app.py --abrir   (exporta y abre la interfaz)
"""

import argparse
import json
import webbrowser
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

import clasificador_correos as app

BASE = Path(__file__).resolve().parent


def parametros(pipeline) -> dict:
    escalador, nb = pipeline[0], pipeline[-1]
    return {
        "media": escalador.mean_.tolist(),
        "escala": escalador.scale_.tolist(),
        "clases": [str(c) for c in nb.classes_],
        "priori": nb.class_prior_.tolist(),
        "theta": nb.theta_.tolist(),
        "var": nb.var_.tolist(),
    }


def construir(datos) -> dict:
    entrenamiento, prueba = app.separar_datos(datos)
    modelo = app.Cascada.entrenar(entrenamiento)
    etapas, exactitud = app.evaluar(modelo, prueba)
    return {
        "rasgos": [
            {"nombre": n, "descripcion": r.descripcion, "minimo": r.minimo,
             "maximo": r.maximo, "entero": r.entero}
            for n, r in app.RASGOS.items()
        ],
        "filtro": parametros(modelo.filtro),
        "importancia": parametros(modelo.importancia),
        "exactitud": float(exactitud),
        "etapas": [
            {
                "titulo": e.titulo,
                "clases": list(e.clases),
                "reporte": classification_report(
                    e.reales, e.predichas, labels=e.clases,
                    output_dict=True, zero_division=0),
                "matriz": confusion_matrix(e.reales, e.predichas, labels=e.clases).tolist(),
            }
            for e in etapas
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta el modelo a la interfaz.")
    parser.add_argument("--abrir", action="store_true", help="abre la interfaz en el navegador")
    args = parser.parse_args()
    contenido = construir(app.cargar_datos(BASE / "datos" / "correos.csv"))
    destino = BASE / "app_web" / "modelo.js"
    destino.write_text(
        "const MODELO = " + json.dumps(contenido, ensure_ascii=False, default=float) + ";\n",
        encoding="utf-8")
    print(f"Modelo exportado: {destino}")
    if args.abrir:
        webbrowser.open((BASE / "app_web" / "index.html").as_uri())


if __name__ == "__main__":
    main()

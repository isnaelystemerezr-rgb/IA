"""Pruebas sin servicios externos, pantallas ni entrada interactiva real."""

import io
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

import clasificador_correos as app


class PruebasClasificador(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datos = app.validar_datos(app.generar_datos())
        cls.train, cls.test = app.separar_datos(cls.datos)
        cls.modelo = app.Cascada.entrenar(cls.train)

    def test_datos_y_particion_reproducibles(self):
        self.assertEqual(len(self.datos), 5000)
        pd.testing.assert_frame_equal(self.datos, app.generar_datos())
        ham = self.datos["clase"] == "ham"
        self.assertTrue(self.datos.loc[~ham, "importancia"].isna().all())
        self.assertEqual(set(self.datos.loc[ham, "importancia"]), set(app.IMPORTANCIAS))
        self.assertEqual((len(self.train), len(self.test)), (3500, 1500))
        self.assertTrue(self.train.index.intersection(self.test.index).empty)
        _, otra_prueba = app.separar_datos(self.datos)
        pd.testing.assert_index_equal(self.test.index, otra_prueba.index)
        total = self.datos["importancia"].fillna("spam").value_counts()
        prueba = self.test["importancia"].fillna("spam").value_counts()
        self.assertTrue((prueba.sub(0.30 * total).abs() < 1).all())

    def test_ajuste_sin_fuga_por_etapa(self):
        ham = self.train[self.train["clase"] == "ham"]
        for modelo, filas, objetivo in [(self.modelo.filtro, self.train, "clase"),
                                         (self.modelo.importancia, ham, "importancia")]:
            self.assertIsInstance(modelo[-1], GaussianNB)
            np.testing.assert_allclose(modelo[0].mean_, filas[app.COLUMNAS].mean())
            np.testing.assert_array_equal(modelo[-1].class_count_,
                                          filas[objetivo].value_counts().loc[modelo.classes_])

    def test_salto_de_segunda_etapa_y_orden_en_lote_mixto(self):
        filtro, importancia = Mock(), Mock()
        modelo = app.Cascada(filtro, importancia)
        lote = self.test.iloc[:3]
        filtro.predict.return_value = np.array(["spam", "spam", "spam"])
        _, final = modelo.predecir(lote)
        np.testing.assert_array_equal(final, ["spam"] * 3)
        importancia.predict.assert_not_called()

        filtro.predict.return_value = np.array(["ham", "spam", "ham"])
        importancia.predict.return_value = np.array(["muy importante", "importante"])
        _, final = modelo.predecir(lote)
        np.testing.assert_array_equal(final, ["muy importante", "spam", "importante"])
        importancia.predict.assert_called_once()
        pd.testing.assert_frame_equal(importancia.predict.call_args.args[0], lote[app.COLUMNAS].iloc[[0, 2]])

    def test_evaluacion_distingue_ham_real_de_ruta_predicha(self):
        etapas, exactitud = app.evaluar(self.modelo, self.test)
        ruta, final = self.modelo.predecir(self.test)
        pd.testing.assert_series_equal(etapas[0].reales, self.test["clase"])
        np.testing.assert_array_equal(etapas[0].predichas, ruta)
        # La etapa 2 se evalúa sobre todos los ham reales, no solo los que pasan el filtro.
        ham = self.test[self.test["clase"] == "ham"]
        pd.testing.assert_series_equal(etapas[1].reales, ham["importancia"])
        np.testing.assert_array_equal(etapas[1].predichas,
                                      self.modelo.importancia.predict(ham[app.COLUMNAS]))
        self.assertAlmostEqual(exactitud, (self.test["importancia"].fillna("spam") == final).mean())

    def test_rechaza_rasgos_y_etiquetas_invalidos(self):
        ejemplo = self.datos[self.datos["clase"] == "ham"].iloc[[0]].astype(object)
        for campo, valor in [("frecuencia_palabras_clave", float("nan")), ("enlaces", -1),
                             ("exclamaciones", 1.5), ("frecuencia_palabras_clave", float("inf")),
                             ("longitud_palabras", "texto"), ("dominio_sospechoso", 2),
                             ("importancia", None), ("importancia", "urgente"), ("clase", "otra")]:
            with self.subTest(campo=campo, valor=valor), self.assertRaises(ValueError):
                app.validar_datos(ejemplo.assign(**{campo: valor}))
        with self.assertRaisesRegex(ValueError, "vacía"):
            app.validar_datos(ejemplo.assign(clase="spam"))
        with self.assertRaisesRegex(ValueError, "4 correos"):
            app.separar_datos(ejemplo)

    def test_errores_indican_las_filas(self):
        datos = self.datos.copy()
        datos.loc[[3, 7], "enlaces"] = -1
        with self.assertRaisesRegex(ValueError, r"'enlaces'.*Filas: 3, 7\.$"):
            app.validar_datos(datos)
        datos = self.datos.copy()
        malas = datos.index[:8]
        datos.loc[malas, "clase"] = "Ham"
        with self.assertRaisesRegex(ValueError, r"Filas: 0, 1, 2, 3, 4 y 3 más\.$"):
            app.validar_datos(datos)

    def test_csv_informa_numero_de_linea(self):
        with TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "correos.csv"
            datos = self.datos.head(10).copy()
            datos.iloc[4, datos.columns.get_loc("clase")] = "otra"  # 5.ª fila de datos
            datos.to_csv(ruta, index=False)
            with self.assertRaisesRegex(ValueError, r"Filas: 6\.$"):  # línea 1 = cabecera
                app.cargar_datos(ruta)

    def test_entrada_manual_rechaza_separador_de_miles(self):
        # "1.000" y "1,000" no deben leerse como 1 palabra; la coma decimal sí vale.
        respuestas = ["9,8", "2", "1.000", "1,000", "1000", "0", "1"]
        salida = io.StringIO()
        with patch("builtins.input", side_effect=respuestas), redirect_stdout(salida):
            correo = app.leer_correo()
        self.assertEqual(salida.getvalue().count("Entrada no válida"), 2)
        self.assertNotIn("Filas:", salida.getvalue())
        self.assertEqual(correo.loc[0, "longitud_palabras"], 1000)
        self.assertAlmostEqual(correo.loc[0, "frecuencia_palabras_clave"], 9.8)

    def test_csv_invalido_no_se_sobrescribe(self):
        with TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "correos.csv"
            ruta.write_text("otra_columna\n1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Faltan columnas"):
                app.cargar_datos(ruta)
            self.assertEqual(ruta.read_text(encoding="utf-8"), "otra_columna\n1\n")

    def test_sesion_de_consola_completa(self):
        sesion = "".join(f"{linea}\n" for linea in [
            "x",                 # opción de menú inválida
            "1", "2",            # métricas y matrices de confusión
            "3",                 # correo ham:
            "nan", "0",          #   palabras clave: inválida y luego 0
            "1.5", "0",          #   exclamaciones: inválida y luego 0
            "0", "145",          #   longitud: inválida y luego 145
            "0",                 #   enlaces
            "2", "0",            #   dominio: inválido y luego 0
            "3", "9,8", "5", "70", "4", "1",  # correo spam del README
            "4",                 # salir
        ])
        with TemporaryDirectory() as tmp:
            salida = subprocess.run([sys.executable, str(Path(app.__file__).resolve())],
                                    input=sesion, text=True, capture_output=True, cwd=tmp, timeout=60)
            self.assertEqual(salida.returncode, 0, salida.stderr)
            for texto in ["3500 de entrenamiento / 1500 de prueba", "Opción no válida", "f1-score",
                          "ham reales de prueba", "filas: etiqueta real", "Resultado final: Spam",
                          "Resultado final: Ham —", "Hasta pronto."]:
                self.assertIn(texto, salida.stdout)
            self.assertEqual(salida.stdout.count("Entrada no válida"), 4)
            self.assertEqual(len(app.cargar_datos(Path(tmp) / "datos/correos.csv")), 5000)
            for i in (1, 2):
                png = Path(tmp) / f"matrices/etapa_{i}.png"
                self.assertTrue(png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()

"""Pruebas del clasificador por texto: sin internet, sin pantalla."""

import io
import json
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import servidor_web
import texto as nlp

RAIZ = Path(nlp.__file__).resolve().parent


class PruebasTexto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test, cls.resumen = nlp.cargar_texto()
        cls.analizador = nlp.Analizador.entrenar(cls.train, cls.test, cls.resumen)

    # --- datos
    def test_limpieza_de_datos(self):
        self.assertTrue(self.train["mensaje"].map(nlp.normalizar).is_unique)
        self.assertTrue(self.test["mensaje"].map(nlp.normalizar).is_unique)
        comunes = set(self.train["mensaje"].map(nlp.normalizar)) & set(self.test["mensaje"].map(nlp.normalizar))
        self.assertEqual(comunes, set())
        self.assertEqual(set(self.train["tipo"]), {"ham", "spam"})
        self.assertEqual(self.resumen["duplicados_train"], 148)
        self.assertEqual((self.resumen["train"], self.resumen["test"]), (len(self.train), len(self.test)))

    def test_rechaza_csv_invalidos(self):
        with TemporaryDirectory() as tmp:
            carpeta = Path(tmp)
            (carpeta / "train.csv").write_text("mensaje,tipo\nhola,ham\nofertas,otro\n", encoding="utf-8")
            (carpeta / "test.csv").write_text("mensaje,tipo\nhola,ham\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ham.*spam"):
                nlp.cargar_texto(carpeta)
            (carpeta / "train.csv").write_text("texto,tipo\nhola,ham\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "faltan las columnas mensaje"):
                nlp.cargar_texto(carpeta)

    def test_encabezado_con_espacio_y_tildes(self):
        with TemporaryDirectory() as tmp:
            carpeta = Path(tmp)
            (carpeta / "train.csv").write_text("mensaje, tipo\nTu cita médica,ham\nGana dinero,spam\n", encoding="utf-8")
            (carpeta / "test.csv").write_text("mensaje, tipo\nOtra cosa,ham\nGana premios,spam\n", encoding="utf-8")
            train, test, _ = nlp.cargar_texto(carpeta)
            self.assertEqual(list(train["tipo"]), ["ham", "spam"])
            self.assertEqual(len(test), 2)

    # --- rasgos
    def test_extraccion_de_rasgos(self):
        valores = dict(zip(nlp.RASGOS, nlp.extraer_rasgos(["¡GRATIS! Gana $500 en www.premio.com, 2 veces?"])[0]))
        self.assertEqual(valores["n_palabras"], 9)
        self.assertEqual(valores["exclamaciones"], 1)
        self.assertEqual(valores["interrogaciones"], 1)
        self.assertEqual(valores["digitos"], 4)
        self.assertEqual(valores["simbolos_dinero"], 1)
        self.assertEqual(valores["enlaces"], 1)
        self.assertEqual(valores["palabras_comerciales"], 3)  # gratis, gana, premio
        self.assertGreater(valores["prop_mayusculas"], 0.2)
        self.assertEqual(nlp.extraer_rasgos([""]).shape, (1, len(nlp.RASGOS)))

    # --- importancia
    def test_reglas_de_importancia(self):
        casos = {
            "Necesito que firmes el contrato, es urgente": "muy importante",
            "Recordatorio de tu cita de mañana": "importante",
            "Tu pedido ha sido enviado": "importante",
            "Feliz cumpleaños de parte de todo el equipo": "poco importante",
            "Gracias por tu compra": "poco importante",
        }
        for texto, esperado in casos.items():
            with self.subTest(texto=texto):
                self.assertEqual(nlp.importancia(texto)[0], esperado)

    # --- modelos
    def test_los_dos_algoritmos_funcionan_con_datos_nuevos(self):
        for nombre, m in self.analizador.informe["modelos"].items():
            with self.subTest(nombre=nombre):
                self.assertGreater(m["exactitud_prueba"], 0.8)
                self.assertGreater(m["validacion_media"], 0.8)
                self.assertEqual(int(np.sum(m["matriz"])), len(self.test))
        self.assertIn(self.analizador.principal, self.analizador.informe["modelos"])

    def test_principal_se_elige_con_validacion_cruzada(self):
        m = self.analizador.informe["modelos"]
        mejor = max(m, key=lambda n: m[n]["validacion_media"])
        self.assertEqual(self.analizador.principal, mejor)

    def test_analizar_spam_y_ham(self):
        spam = self.analizador.analizar("Gana dinero desde casa sin esfuerzo, haz clic aquí")
        self.assertEqual(spam["resultado"], "spam")
        self.assertIsNone(spam["importancia"])
        ham = self.analizador.analizar("Recordatorio de tu cita médica de mañana")
        self.assertEqual(ham["resultado"], "ham")
        self.assertEqual(ham["importancia"], "muy importante")
        self.assertEqual(len(ham["rasgos"]), len(nlp.RASGOS))
        self.assertEqual([m["nombre"] for m in ham["modelos"]], [nlp.NOMBRE_NB, nlp.NOMBRE_LR])
        for m in ham["modelos"]:
            self.assertTrue(0 <= m["prob_spam"] <= 1)

    def test_texto_no_valido(self):
        for texto in ("", "   ", None, "a" * (nlp.MAX_CARACTERES + 1)):
            with self.subTest(texto=str(texto)[:10]), self.assertRaises(ValueError):
                self.analizador.analizar(texto)

    def test_texto_raro_no_rompe(self):
        for texto in ("😀😀😀", "!!!???", "12345", "<script>alert(1)</script>", "ñ" * 50):
            with self.subTest(texto=texto):
                self.assertIn(self.analizador.analizar(texto)["resultado"], ("spam", "ham"))

    # --- servidor
    def _pedir(self, puerto, ruta, cuerpo=None, metodo=None):
        peticion = urllib.request.Request(f"http://127.0.0.1:{puerto}{ruta}", data=cuerpo, method=metodo,
                                          headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(peticion, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    def test_servidor(self):
        servidor = servidor_web.crear_servidor(self.analizador, 0)
        hilo = threading.Thread(target=servidor.serve_forever, daemon=True)
        hilo.start()
        self.addCleanup(servidor.server_close)
        self.addCleanup(servidor.shutdown)
        puerto = servidor.server_address[1]
        estado, cuerpo = self._pedir(puerto, "/")
        self.assertEqual(estado, 200)
        self.assertIn(b"Clasificador de correos", cuerpo)
        estado, cuerpo = self._pedir(puerto, "/api/estado")
        self.assertEqual(estado, 200)
        self.assertIn("modelos", json.loads(cuerpo))
        estado, cuerpo = self._pedir(puerto, "/api/clasificar", json.dumps({"texto": "Gana dinero gratis"}).encode(), "POST")
        self.assertEqual(estado, 200)
        self.assertEqual(json.loads(cuerpo)["resultado"], "spam")
        for cuerpo_malo in (b"no es json", b'{"otro": 1}', b'{"texto": 5}', b'{"texto": "  "}'):
            with self.subTest(cuerpo=cuerpo_malo):
                self.assertEqual(self._pedir(puerto, "/api/clasificar", cuerpo_malo, "POST")[0], 400)
        self.assertEqual(self._pedir(puerto, "/api/clasificar", b"x" * 30000, "POST")[0], 400)
        self.assertEqual(self._pedir(puerto, "/no-existe")[0], 404)
        self.assertEqual(self._pedir(puerto, "/../clasificador_texto.py")[0], 404)

    # --- consola
    def test_sesion_de_consola(self):
        sesion = "".join(f"{linea}\n" for linea in [
            "x", "1", "2",
            "3", "", "Gana dinero desde casa sin esfuerzo", "",
            "3", "Recordatorio de tu cita médica", "",
            "4"])
        with TemporaryDirectory() as tmp:
            salida = subprocess.run([sys.executable, str(RAIZ / "clasificador_texto.py"), "--datos", str(nlp.CARPETA_DATOS)],
                                    input=sesion, text=True, capture_output=True, cwd=tmp, timeout=120)
            self.assertEqual(salida.returncode, 0, salida.stderr)
            for texto in ["Opción no válida", "Validación cruzada", "Resultado final (Naive Bayes): Spam",
                          "Ham — muy importante", "Rasgos extraídos", "Hasta pronto."]:
                self.assertIn(texto, salida.stdout)
            for archivo in ("texto_nb.png", "texto_lr.png"):
                self.assertTrue((Path(tmp) / "matrices" / archivo).read_bytes().startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()

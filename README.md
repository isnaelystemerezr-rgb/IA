# Clasificador de correos en cascada

- **Autora:** Isnaelys Temerez Rodriguez
- **Carrera:** Ingeniería Informática
- **Año:** 3er año
- **Asignatura:** Introducción a la IA

> **Versión con texto (NLP y dataset en español):** ver la sección [«Versión con texto»](#versión-con-texto-nlp-y-dataset-en-español) al final. El resto de este documento describe la versión original con datos simulados.

Aplicación de consola en Python. Un primer `GaussianNB` decide si el correo es spam o ham (legítimo). Solo si predice **ham**, un segundo `GaussianNB` asigna la importancia. No necesita texto real, servicios externos ni pantalla gráfica.

## Instalación y uso

Desde este directorio, con Python 3.15 (o 3.12–3.14):

```bash
python -m venv .venv
source .venv/bin/activate   # En PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python clasificador_correos.py
```

La primera ejecución crea `datos/correos.csv` con **5000 correos**. Las siguientes leen y validan el mismo archivo, sin sobrescribirlo. Los modelos se entrenan al arrancar. Para elegir otras rutas: `python clasificador_correos.py --datos otro.csv --matrices resultados/`.

| Opción | Resultado |
| --- | --- |
| **1. Ver métricas** | Precisión, exhaustividad, F1 y soporte por clase para cada etapa; exactitud final de la cascada. |
| **2. Mostrar matrices de confusión** | Tablas en consola (filas reales, columnas predichas) y gráficos en `matrices/etapa_1.png` y `matrices/etapa_2.png`. Matplotlib usa `Agg`: no abre ventanas. |
| **3. Clasificar un correo** | Pide los cinco rasgos en orden, repite solo el campo inválido y muestra `Spam` o `Ham — <importancia>`. El campo decimal admite coma o punto; los enteros se escriben sin separadores de miles (`1000`, no `1.000`). |
| **4. Salir** | Finaliza la sesión. |

Por ejemplo, con los datos predeterminados, en la opción **3** introduce `9,8`, `5`, `70`, `4` y `1`, uno por pregunta. El resultado es **Spam**; la etapa de importancia no interviene.

## Datos, entrenamiento y evaluación

El CSV usa UTF-8, separador de columnas `,` y punto decimal. Tanto el CSV como la entrada manual se validan con estos límites inclusivos:

| Columna | Interpretación | Rango |
| --- | --- | --- |
| `frecuencia_palabras_clave` | Porcentaje de palabras clave comerciales sobre el total de palabras | 0–100 |
| `exclamaciones` | Número de signos de exclamación | Entero, 0–50 |
| `longitud_palabras` | Longitud del texto en palabras | Entero, 1–5000 |
| `enlaces` | Número de enlaces | Entero, 0–50 |
| `dominio_sospechoso` | Indicador binario | 0 (no) o 1 (sí) |

Las etiquetas son `clase` (`spam` o `ham`) e `importancia` (vacía para spam; `poco importante`, `importante` o `muy importante` para ham). Si se usa un CSV propio, debe contener al menos cuatro ejemplos de cada una de las cuatro clases finales. Si alguna fila no es válida, el mensaje indica sus números de línea en el archivo (la línea 1 es la cabecera).

- **Generación:** NumPy muestrea perfiles de clase solapados con semilla **42**. Por ejemplo, la longitud es lognormal, no todos los spam tienen dominio sospechoso y algunos ham también lo tienen.
- **Partición:** un único reparto estratificado por etiqueta final conserva las proporciones de spam y de los tres tipos de ham. Son **3500 filas de entrenamiento y 1500 de prueba** en el dataset generado. Cada modelo tiene su propio `StandardScaler`, ajustado únicamente en su entrenamiento: todos los correos para el filtro y solo los ham reales para importancia.
- **Lectura de métricas:** la etapa 1 se mide en toda la prueba; la etapa 2, de forma aislada, en **todos los ham reales de prueba**, incluso si el filtro los habría rechazado. La exactitud de la cascada sí cuenta los errores del filtro: para acertar un ham deben ser correctas tanto su ruta como su importancia. Las cifras describen estos datos sintéticos, no un buzón real.

## Pruebas

```bash
python -m unittest discover -s tests -v
```

El código completo, incluida una nota final sobre Bag of Words, TF-IDF y regresión logística, está en [`clasificador_correos.py`](clasificador_correos.py).

## Interfaz gráfica

```bash
python exportar_app.py --abrir
```

Entrena los modelos con `datos/correos.csv`, escribe sus parámetros en `app_web/modelo.js` y abre `app_web/index.html` en el navegador. Tiene tres pestañas: clasificar, métricas y matrices.

La carpeta `app_web/` funciona sin Python ni conexión: las predicciones se calculan en JavaScript con los parámetros exportados. Es la carpeta que se usará para crear la APK (todavía no incluida). Si cambian los datos o el modelo, hay que ejecutar de nuevo `exportar_app.py`.

## Versión con texto (NLP y dataset en español)

Esta versión recibe el **texto del correo**: el usuario lo escribe y el programa extrae solo los rasgos. Usa un dataset en español (`datos/texto/train.csv` y `test.csv`, de [softecapps/spam_ham_spanish](https://huggingface.co/datasets/softecapps/spam_ham_spanish), licencia Apache-2.0).

```bash
python clasificador_texto.py        # consola
python servidor_web.py --abrir      # interfaz web local (http://127.0.0.1:8000)
python -m unittest discover -s tests -v
```

No necesita librerías nuevas: usa las de `requirements.txt` y la biblioteca estándar. La interfaz web **solo funciona mientras `servidor_web.py` esté en marcha**, porque el análisis del texto se hace en Python.

| Elemento | Qué hace |
| --- | --- |
| `texto.py` | Carga y limpieza de datos, rasgos, modelos, evaluación y reglas de importancia |
| `clasificador_texto.py` | Menú de consola: métricas, matrices, clasificar un texto |
| `servidor_web.py` y `web_texto/` | Servidor local (127.0.0.1) y su interfaz: clasificar, métricas y matrices en color |
| `tests/test_texto.py` | 12 pruebas: datos, rasgos, reglas, modelos, servidor y sesión de consola |

**Procesamiento del texto (scikit-learn):**
- **Palabras:** `TfidfVectorizer` con unigramas y bigramas, minúsculas y sin tildes.
- **Rasgos numéricos del texto:** palabras, caracteres, longitud media de palabra, exclamaciones, interrogaciones, proporción de mayúsculas, dígitos, símbolos de dinero, enlaces y palabras comerciales (lista propia).

**Algoritmos:** Naive Bayes multinomial y regresión logística, con los mismos rasgos. El **modelo principal se elige con validación cruzada de 5 partes** sobre el entrenamiento; el test solo se usa para evaluar.

**Limpieza de datos:** se quitan 148 mensajes duplicados y 2 textos con etiquetas contradictorias del entrenamiento, y 2 mensajes del test que ya estaban en el entrenamiento. Quedan 846 mensajes para entrenar y 207 para probar.

| Algoritmo | Validación cruzada | Prueba |
| --- | --- | --- |
| Naive Bayes (principal) | 91,7 % | 90,3 % |
| Regresión logística | 90,3 % | 86,0 % |

**Limitaciones que hay que decir:**
- Los mensajes son **frases cortas de unas 7 palabras**, casi sin enlaces, mayúsculas ni signos. Parecen generados, no son correos reales.
- El dataset **no tiene importancia**: se calcula con **reglas propias** (palabras como «urgente», «contrato» o «cita»). Es una etiqueta aproximada y no se puede medir su exactitud.
- Algunas etiquetas del dataset son dudosas, y con un solo reparto de datos las cifras pueden variar un poco con otra semilla o versión de las librerías.

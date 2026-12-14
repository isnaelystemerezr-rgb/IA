#!/usr/bin/env python3
"""Interfaz web local del clasificador por texto (solo biblioteca estándar).

Uso:  python servidor_web.py --abrir
Abre http://127.0.0.1:8000. Solo responde en este equipo (127.0.0.1).
"""

import argparse
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import texto as nlp

WEB = Path(__file__).resolve().parent / "web_texto"
ARCHIVOS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/estilo.css": ("estilo.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
MAX_CUERPO = 20_000  # bytes


def crear_servidor(analizador: nlp.Analizador, puerto: int = 8000) -> ThreadingHTTPServer:
    class Manejador(BaseHTTPRequestHandler):
        def _enviar(self, codigo: int, contenido: bytes, tipo: str) -> None:
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(contenido)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(contenido)

        def _json(self, codigo: int, datos: dict) -> None:
            self._enviar(codigo, json.dumps(datos, ensure_ascii=False).encode("utf-8"),
                         "application/json; charset=utf-8")

        def do_GET(self) -> None:
            ruta = self.path.split("?", 1)[0]
            if ruta == "/api/estado":
                self._json(200, analizador.informe)
            elif ruta in ARCHIVOS:
                archivo, tipo = ARCHIVOS[ruta]
                self._enviar(200, (WEB / archivo).read_bytes(), tipo)
            else:
                self._json(404, {"error": "No encontrado."})

        def do_POST(self) -> None:
            if self.path.split("?", 1)[0] != "/api/clasificar":
                self._json(404, {"error": "No encontrado."})
                return
            try:
                largo = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                largo = -1
            if not 0 < largo <= MAX_CUERPO:
                self._json(400, {"error": "Cuerpo de la petición no válido."})
                return
            try:
                cuerpo = json.loads(self.rfile.read(largo).decode("utf-8"))
                texto = cuerpo["texto"]
                if not isinstance(texto, str):
                    raise TypeError
            except (ValueError, KeyError, TypeError):
                self._json(400, {"error": "Se esperaba un JSON con el campo 'texto'."})
                return
            try:
                self._json(200, analizador.analizar(texto))
            except ValueError as error:
                self._json(400, {"error": str(error)})

        def log_message(self, formato, *args) -> None:  # silencia el registro por petición
            pass

    return ThreadingHTTPServer(("127.0.0.1", puerto), Manejador)


def main() -> int:
    parser = argparse.ArgumentParser(description="Interfaz web local del clasificador por texto.")
    parser.add_argument("--puerto", type=int, default=8000, help="puerto local (por defecto: 8000)")
    parser.add_argument("--abrir", action="store_true", help="abre la interfaz en el navegador")
    args = parser.parse_args()
    try:
        analizador = nlp.preparar()
        servidor = crear_servidor(analizador, args.puerto)
    except (ValueError, OSError) as error:
        print(f"No se pudo iniciar: {error}", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{servidor.server_address[1]}"
    print(f"Interfaz lista en {url}  (Ctrl+C para detener)")
    if args.abrir:
        webbrowser.open(url)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
    finally:
        servidor.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

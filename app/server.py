"""Servidor web de la zona de pruebas (Tornado + API JSON + página estática).

Ejecutar desde la raíz del proyecto con el entorno ``nlp_env``::

    python -m app.server

y abrir http://127.0.0.1:8000

Se usa Tornado porque ya está instalado en el entorno (dependencia de Jupyter), de
modo que no hace falta instalar ningún framework nuevo.

=====================  ==========================================================
GET  /                 Página de pruebas (app/static/index.html)
GET  /api/status       Estado de carga y modelo utilizado con sus métricas de test
POST /api/analyze      Ejecuta CustomerSupportPipeline (mejor modelo + top 3 + RAG)
=====================  ==========================================================
"""
from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor

import tornado.ioloop
import tornado.web

from app import config
from app.services import SupportService

log = logging.getLogger("app")

SERVICE = SupportService()
EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="api")


class ApiHandler(tornado.web.RequestHandler):
    def set_default_headers(self):
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.set_header("Cache-Control", "no-store")

    def send(self, data, status: int = 200):
        self.set_status(status)
        self.finish(json.dumps(data, ensure_ascii=False, default=str))

    def write_error(self, status_code, **kwargs):
        msg = self._reason
        if "exc_info" in kwargs:
            exc = kwargs["exc_info"][1]
            if not isinstance(exc, tornado.web.HTTPError):
                msg = f"{type(exc).__name__}: {exc}"
        self.finish(json.dumps({"error": msg}, ensure_ascii=False))


class StatusHandler(ApiHandler):
    def get(self):
        self.send(SERVICE.status())


class AnalyzeHandler(ApiHandler):
    async def post(self):
        try:
            body = json.loads(self.request.body or b"{}")
        except json.JSONDecodeError:
            return self.send({"error": "JSON no válido"}, 400)
        message = str(body.get("message", "")).strip()
        if not message:
            return self.send({"error": "Introduce un mensaje."}, 400)
        if len(message) > 2000:
            return self.send({"error": "El mensaje es demasiado largo (máx. 2000 caracteres)."}, 400)
        if SERVICE.state != "ready":
            return self.send({"error": SERVICE.error or "Los modelos todavía se están cargando."}, 503)
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            EXECUTOR, lambda: SERVICE.analyze(message))
        self.send(result)


class IndexHandler(tornado.web.RequestHandler):
    def get(self):
        self.set_header("Cache-Control", "no-cache")
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.finish((config.STATIC_DIR / "index.html").read_bytes())


def make_app() -> tornado.web.Application:
    return tornado.web.Application([
        (r"/", IndexHandler),
        (r"/api/status", StatusHandler),
        (r"/api/analyze", AnalyzeHandler),
        (r"/static/(.*)", tornado.web.StaticFileHandler, {"path": str(config.STATIC_DIR)}),
    ], compress_response=True)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    SERVICE.start_loading()
    make_app().listen(config.PORT, address=config.HOST)
    log.info("Aplicación disponible en http://%s:%s", config.HOST, config.PORT)
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    main()

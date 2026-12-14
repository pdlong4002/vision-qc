import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import ai, health, images, inspect, products
from app.core.config import settings
from app.services.product_service import product_service


@asynccontextmanager
async def lifespan(_: FastAPI):
    product_service.open()
    yield


def create_app() -> FastAPI:
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for router in (health.router, products.router, inspect.router, images.router, ai.router):
        app.include_router(router, prefix=settings.api_prefix)
    return app


app = create_app()

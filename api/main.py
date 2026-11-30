# Creates the app and runs startup
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.registry import UnknownModelError, load_default_registry
from api.routes import router

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.registry = load_default_registry()
    yield

app = FastAPI(
    title="Sentiment Service",
    description="Serves VADER and BiLSTM sentiment models behind one interface.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)

@app.exception_handler(UnknownModelError)
async def unknown_model_handler(request: Request, exc: UnknownModelError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc), "available_models": exc.available},
    )
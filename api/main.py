from fastapi import FastAPI

from api.routes import router

app = FastAPI(
    title="Sentiment Service",
    description="Serves VADER and biLSTM sentiment models behind one interface",
    version="0.1.0",
)

app.include_router(router)
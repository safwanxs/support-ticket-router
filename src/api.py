"""FastAPI service for Support Ticket Router."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.train import route_ticket

app = FastAPI(title="Support Ticket Router", version="1.0.0")


class TicketRequest(BaseModel):
    text: str = Field(..., min_length=5)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/route")
def route_endpoint(payload: TicketRequest) -> dict:
    try:
        return route_ticket(payload.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

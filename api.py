"""Minimal REST API for the Home Energy Assistant."""

from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference import analyze_home_energy, predict_appliance_load

app = FastAPI(title="Home Energy Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class EnergyCheckInput(BaseModel):
    T1: float = Field(..., description="Kitchen temperature (°C)")
    RH_1: float = Field(..., description="Kitchen humidity (%)")
    T2: float = Field(..., description="Living room temperature (°C)")
    RH_2: float = Field(..., description="Living room humidity (%)")
    T_out: float = Field(..., description="Outdoor temperature (°C)")
    RH_out: float = Field(..., description="Outdoor humidity (%)")
    timestamp: Optional[str] = None
    hour: Optional[float] = None
    day_of_week: Optional[int] = None
    actual_watts: Optional[float] = Field(None, ge=0, description="Optional live meter reading in Watts")
    actual_wh_10min: Optional[float] = Field(None, ge=0, description="Optional 10-min meter reading in Wh")
    tariff_per_kwh: float = Field(0.15, ge=0, description="Standard electricity rate per kWh")
    peak_tariff_per_kwh: float = Field(0.25, ge=0, description="Peak electricity rate per kWh")
    co2_kg_per_kwh: float = Field(0.42, ge=0, description="Grid CO2 factor (kg per kWh)")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(payload: EnergyCheckInput):
    """Main endpoint: returns summary, 24h outlook, drivers, cost/CO2, and optional meter check."""
    try:
        return analyze_home_energy(**payload.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict")
def predict(payload: EnergyCheckInput):
    """Lightweight backward-compatible endpoint returning core numbers only."""
    try:
        return predict_appliance_load(
            T1=payload.T1,
            RH_1=payload.RH_1,
            T2=payload.T2,
            RH_2=payload.RH_2,
            T_out=payload.T_out,
            RH_out=payload.RH_out,
            timestamp=payload.timestamp,
            hour=payload.hour,
            day_of_week=payload.day_of_week,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
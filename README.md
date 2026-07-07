# VOLTEX — Volatility-Triggered Operational Early-Warning System

A two-layer predictive analytics framework that warns an on-call Site Reliability Engineer (SRE) of elevated trading-platform stress risk **before the market opens** — combining a machine-learning ensemble with a guardrail-constrained LLM agent.

**ALY 6080: Integrated Experiential Learning · Northeastern University · Spring 2026**
Sponsor: Fidelity Investments (academic project)

---

## The problem

At scale, a trading platform's availability is a matter of customer trust and revenue — and outages tend to strike exactly when markets get turbulent and customers most need access (e.g. Fidelity's May 2025 and Aug 2024 login disruptions during volatile sessions). VOLTEX asks: **can we give the on-call SRE a validated, plain-English warning of platform-stress risk at least 15 minutes before the 9:30 ET open, in under 5 seconds, with full guardrail compliance?**

## How it works

Every morning around 9:15 ET, VOLTEX runs a three-step loop — **read** overnight market signals, **decide** the day's risk tier, and **explain** the call to the engineer:

- **Layer 1 — ML ensemble:** classifies each trading day into one of four risk tiers (Normal / Moderate / High / Critical), forecasts next-day volume, and flags structural anomalies. Uses XGBoost, Prophet, Isolation Forest, and SHAP for explainability.
- **Layer 2 — Constrained LLM agent:** translates Layer 1's compressed output into an auditable, plain-English alert, grounded in retrieved historical-crisis precedents via RAG (ChromaDB). A strict architectural boundary means **raw market data never reaches the LLM**, bounding hallucination risk by design.
- **SRE dashboard:** surfaces the alert to the engineer — advisory only, never autonomous action.

## Key results

Evaluated on a held-out 2018 ticker-day window (9 of 10 acceptance gates passed):

- **Macro-F1: 0.780** on the {High, Critical} tiers (gate ≥ 0.77 — PASS)
- **Precision 0.955 / Recall 0.842** on alert classes (PASS)
- **Crisis recall:** 5 of 6 documented crises flagged High/Critical
- **Guardrail compliance: 100%** — every alert valid by construction
- **Agent p95 latency: 4.25s** — inside the 5-second pre-open window

## Data

S&P 500 five-year OHLCV dataset (~619K rows, 505 tickers, 2013–2018), supplemented by yfinance (SPY/VIX), the FRED economic calendar, and a curated corpus of ~30 historical-crisis precedent documents. No proprietary or personal data.

## Tech stack

Python · XGBoost · Prophet · Isolation Forest · SHAP · Retrieval-Augmented Generation (ChromaDB) · Streamlit (dashboard)

## Repository structure
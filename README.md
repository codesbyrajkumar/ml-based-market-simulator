You can visit this site on https://ml-based-market-simulator.streamlit.app/
For More Information Contact me on github.

# ML-Based Market Simulator

A simulated electronic trading exchange and quantitative research platform featuring a limit order book, algorithmic market-making strategies, machine learning experiments, backtesting, market microstructure analytics, and a real-time dashboard.

## Overview

ML-Based Market Simulator is an end-to-end Python project designed to explore electronic market mechanics, algorithmic market making, execution quality, and quantitative trading research.

The platform simulates an exchange environment where orders interact through a price-time-priority matching engine. It supports multiple market-making strategies, market regimes, historical event replay, performance evaluation, and machine learning experiments.

**This is a research and educational simulator. It does not connect to a live exchange or execute real-money trades.**

## Key Features

### 1. Exchange and Order Book
- Limit and market orders
- Price-time-priority matching
- Partial order execution
- Order cancellation
- Trade generation
- Bid and ask depth tracking

### 2. Market Simulation
- Geometric Brownian Motion price process
- Normal, trending, and high-volatility scenarios
- Simulated order flow
- Event recording and replay

### 3. Market-Making Strategies
- Basic Market Maker
- Avellaneda–Stoikov Market Maker
- Adaptive Market Maker
- Inventory-aware quoting
- Spread and position management

### 4. Backtesting and Research
- Strategy performance evaluation
- Multi-seed validation
- Scenario-based testing
- Parameter sweeps
- Paired strategy comparison
- Execution quality analysis
- Adverse selection research

### 5. Machine Learning
- Adverse selection classification
- Market direction prediction experiments
- Feature engineering
- Feature ablation experiments
- Model evaluation and robustness analysis

Machine learning experiments are kept separate from live quoting decisions because the synthetic research results do not establish a reliable predictive edge.

### 6. Market Microstructure Analytics
- Bid-ask spread
- Order book depth
- Order book imbalance
- Microprice deviation
- Trade flow imbalance
- Realized volatility

### 7. Market Regime Detection
- Warm-up
- Normal
- Trending
- High volatility
- Illiquid

### 8. API and Dashboard
- FastAPI REST API
- WebSocket market updates
- Streamlit dashboard
- Live order book visualization
- Recent trades
- Market statistics
- Risk and portfolio monitoring

## Architecture

```text
ML-Based Market Simulator
│
├── engine/
│   ├── Order
│   ├── PriceLevel
│   ├── OrderBook
│   ├── MatchingEngine
│   └── Trade
│
├── market_simulator/
│   ├── Price Process
│   ├── Order Flow
│   ├── Scenarios
│   └── Event Replay
│
├── market_maker/
│   ├── Basic Market Maker
│   ├── Avellaneda-Stoikov
│   └── Adaptive Market Maker
│
├── backtesting/
│   ├── Backtester
│   ├── Performance Metrics
│   ├── Validation
│   └── Execution Analysis
│
├── ml/
│   ├── Feature Engineering
│   ├── Adverse Selection
│   └── Prediction Experiments
│
├── api/
│   └── FastAPI and WebSockets
│
├── dashboard/
│   └── Streamlit Dashboard
│
├── risk/
├── portfolio/
├── reports/
└── tests/
```

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Numerical Computing | NumPy, SciPy |
| Data Analysis | Pandas |
| Machine Learning | Scikit-learn, XGBoost |
| Backend | FastAPI |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Validation | Pytest |
| Code Quality | Ruff |
| Package Management | uv |

## Installation

### Requirements
- Python 3.11+
- uv
- Git

### Clone the repository

```bash
git clone https://github.com/codesbyrajkumar/ml-based-market-simulator.git
cd ml-based-market-simulator
```

### Install dependencies

```bash
uv sync --all-groups
```

### Run tests

```bash
uv run pytest
```

### Run the API

```bash
uv run uvicorn api.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Run the dashboard

```bash
uv run streamlit run dashboard/app.py
```

Check the project configuration and entry points if your local launch commands differ.

## Research Findings

The project includes comparative strategy validation across simulated market scenarios.

In one five-seed validation:

| Metric | Basic Market Maker | Avellaneda–Stoikov |
|---|---:|---:|
| Mean P&L | 98,485 | 94,789 |
| Mean Sharpe | 1.063 | 0.980 |
| Mean Drawdown | 60,429 | 63,498 |
| Worst P&L | -16,151 | -334 |

These results are specific to the simulator's configuration and synthetic market scenarios. They should not be interpreted as evidence of real-world profitability.

Machine learning experiments also investigated adverse selection and market direction prediction. The results did not establish a sufficiently robust predictive advantage for integration into the market-making strategy.

## Testing

The project includes automated tests for exchange mechanics, order matching, market simulation, strategy behavior, backtesting, APIs, and other components.

Run:

```bash
uv run pytest
```

## Limitations

- Uses simulated rather than live market data.
- Market behavior is generated using configurable synthetic processes.
- Machine learning results are dependent on the simulated dataset.
- Backtesting results do not guarantee future performance.
- Not designed for live trading or production exchange connectivity.

## Future Development

- Calibration against real market data
- More advanced execution models
- Improved market impact modeling
- Additional market-making strategies
- More robust out-of-sample ML evaluation
- Performance optimization

## Author

**Raj Kumar**

GitHub: [@codesbyrajkumar](https://github.com/codesbyrajkumar)

## Disclaimer

This project is intended for educational, research, and simulation purposes only. It is not financial advice or a live trading system.

I am soo lazy to create a README.md. So, this is AI Generated.

<div align="center">

# 🏦 AI Hedge Fund

**Sistema multi-agente di analisi finanziaria con intelligenza artificiale**
**Multi-agent AI-powered financial analysis system**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-FF6B35?style=for-the-badge)](https://github.com/langchain-ai/langgraph)
[![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Educational](https://img.shields.io/badge/Purpose-Educational%20Only-orange?style=for-the-badge)]()

> ⚠️ **Solo per scopi educativi e di ricerca. Non esegue operazioni finanziarie reali.**
> ⚠️ **For educational and research purposes only. No real financial operations are executed.**

</div>

---

## 🇮🇹 Descrizione (Italiano)

**AI Hedge Fund** è un sistema avanzato di analisi finanziaria multi-agente, costruito su [LangGraph](https://github.com/langchain-ai/langgraph), che simula il funzionamento di un hedge fund istituzionale alimentato da intelligenza artificiale.

Il sistema integra **20 agenti analisti** specializzati — ognuno con una filosofia di investimento unica ispirata ai più grandi investitori della storia — orchestrati da una pipeline APEX a **8 livelli** per l'analisi intraday. Ogni decisione di trading attraversa un processo rigoroso che include analisi fondamentale, tecnica, sentiment, risk management e una debate chamber dove due istanze di Claude si confrontano in modo adversariale prima di emettere un verdetto.

**Il sistema non esegue operazioni reali.** Ogni segnale è simulato e serve esclusivamente per ricerca, backtesting e comprensione dei meccanismi decisionali dell'AI applicata alla finanza.

### ✨ Caratteristiche principali

- 🧠 **20 agenti AI** con filosofie diverse (Value, Growth, Macro, Contrarian)
- ⚡ **Pipeline APEX a 8 layer** per analisi intraday avanzata
- 🤖 **Multi-LLM support**: Claude, GPT-4, DeepSeek, Gemini, Groq, Ollama (locale)
- 🔄 **Debate Chamber adversariale**: Bull vs Bear con Claude Opus + Facilitator Sonnet
- 📊 **DRL Engine**: PPO per-regime con stable-baselines3
- 🧬 **Vector Memory**: ChromaDB per apprendimento continuo post-trade
- 📈 **Backtesting istituzionale**: Sharpe, Sortino, Max Drawdown
- 🖥️ **Interfaccia React** drag-and-drop per configurazione visiva degli agenti
- 🔌 **REST API FastAPI** completa su porta 8000

---

## 🇬🇧 Description (English)

**AI Hedge Fund** is an advanced multi-agent financial analysis system built on [LangGraph](https://github.com/langchain-ai/langgraph), simulating the decision-making process of an AI-powered institutional hedge fund.

The system integrates **20 specialized analyst agents** — each embodying a unique investment philosophy inspired by the greatest investors in history — orchestrated by an **8-layer APEX pipeline** for intraday analysis. Every trading signal goes through a rigorous process including fundamental analysis, technical analysis, sentiment, risk management, and an adversarial debate chamber where two Claude instances argue Bull vs Bear before issuing a verdict.

**The system does not execute real trades.** All signals are simulated and serve exclusively for research, backtesting, and understanding AI decision-making in finance.

### ✨ Key Features

- 🧠 **20 AI agents** with distinct investment philosophies (Value, Growth, Macro, Contrarian)
- ⚡ **8-layer APEX pipeline** for advanced intraday analysis
- 🤖 **Multi-LLM support**: Claude, GPT-4, DeepSeek, Gemini, Groq, Ollama (local)
- 🔄 **Adversarial Debate Chamber**: Bull vs Bear with Claude Opus + Sonnet Facilitator
- 📊 **DRL Engine**: Per-regime PPO with stable-baselines3
- 🧬 **Vector Memory**: ChromaDB for continuous post-trade learning
- 📈 **Institutional Backtesting**: Sharpe, Sortino, Max Drawdown metrics
- 🖥️ **React UI**: Drag-and-drop agent configuration interface
- 🔌 **Full FastAPI REST API** on port 8000

---

## 📐 Architettura del Sistema / System Architecture

### 🤖 I 20 Agenti Analisti / The 20 Analyst Agents

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          SISTEMA MULTI-AGENTE                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│  💎 VALUE INVESTORS (9)            📡 MACRO / CONTRARIAN (4)              │
│  ┌───────────────────────────┐    ┌────────────────────────────┐           │
│  │ • Warren Buffett          │    │ • Nassim Taleb             │           │
│  │ • Ben Graham              │    │ • Michael Burry            │           │
│  │ • Charlie Munger          │    │ • Stanley Druckenmiller    │           │
│  │ • Aswath Damodaran        │    │ • Cathie Wood              │           │
│  │ • Mohnish Pabrai          │    └────────────────────────────┘           │
│  │ • Phil Fisher             │                                             │
│  │ • Peter Lynch             │    🔬 SPECIALIST ANALYSTS (5)               │
│  │ • Bill Ackman             │    ┌────────────────────────────┐           │
│  │ • Rakesh Jhunjhunwala     │    │ • Fundamentals Agent       │           │
│  └───────────────────────────┘    │ • Technicals Agent         │           │
│                                   │ • Valuation Agent          │           │
│  🛡️ SISTEMA (3)                   │ • Sentiment Agent          │           │
│  ┌───────────────────────────┐    │ • News Sentiment Agent     │           │
│  │ • Growth Agent            │    └────────────────────────────┘           │
│  │ • Edgar Analyst (SEC)     │                                             │
│  │ • Adversarial Agent ⚔️   │  ← sfida il consenso (order=99)             │
│  └───────────────────────────┘                                             │
│                                                                            │
│           ↓ tutti i segnali confluiscono in ↓                              │
│      ┌──────────────────┐     ┌──────────────────────┐                     │
│      │  Risk Manager    │ ──► │  Portfolio Manager   │                     │
│      └──────────────────┘     └──────────────────────┘                     │
└─────────────────────────────────────────────────────────────────────────────┘
```

### ⚡ Pipeline APEX — 8 Layer Intraday

APEX (**A**utonomous **P**erformance **Ex**ecution) è il cuore del sistema intraday.

```mermaid
flowchart LR
    A(["▶ START"]) --> L0["🌍 L0
Global Regime
SPY + VIX"]
    L0 --> L1["🐝 L1
Swarm
6 agenti async"]
    L1 --> L2["🎯 L2
Strategy
Selector"]
    L2 --> L3["⚔️ L3
Debate
Chamber"]
    L3 --> V{"Verdict?"}
    V -->|uncertain| STOP(["🚫 BLOCCO"])
    V -->|"bullish / bearish"| L4["📐 L4
Trader Agent
Kelly × 0.4"]
    L4 --> L5["🛡️ L5
Risk Team
Monte Carlo"]
    L5 --> L6["🤖 L6
DRL Engine
PPO"]
    L6 --> L7["🧠 L7
Reflective
ChromaDB"]
    L7 --> END(["✅ DECISIONE"])
    style A fill:#01696f,color:#fff
    style END fill:#437a22,color:#fff
    style STOP fill:#a12c7b,color:#fff
    style V fill:#964219,color:#fff
```

| Layer | Componente | Funzione | Tecnologia |
|-------|-----------|----------|-----------|
| **L0** | Global Regime Detector | Classifica mercato: Bull/Bear/Chop/Crisis + livello VIX | Polygon.io, ADX(14) |
| **L1** | Analyst Swarm | 6 agenti in parallelo: macro, catalyst, sentiment, technical, options_flow, microstructure | asyncio, timeout 25s |
| **L2** | Strategy Selector | Sceglie strategia: Tudor Filter, ORB, Gap&Go, Minervini, VWAP Reversion | Logica deterministica |
| **L3** | Debate Chamber | Round1+2 Bull (Claude Opus) vs Bear (Claude Opus) + Facilitator (Claude Sonnet) | Claude Opus + Sonnet |
| **L4** | Trader Agent | Kelly × 0.4, cap 2% portfolio, R:R minimo 1.5 — zero LLM | Pure computation |
| **L5** | Risk Team | 3 prospettive LLM (risk-seeking/neutral/conservative) + Monte Carlo 1000 path GBM | Claude Sonnet |
| **L6** | DRL Engine | PPO per-regime, state vector 30 feature, threshold confidence 0.55 | stable-baselines3 |
| **L7** | Reflective Agent | Pre-trade: query ChromaDB trades simili. Post-trade: riflessione + aggiorna SwarmAgentWeight | ChromaDB, Claude |

### 🏗️ Stack Tecnologico / Tech Stack

```
┌──────────────────────────────────────────────────────────────────┐
│                         FRONTEND                                 │
│   React 18 · TypeScript · Vite 5 · Tailwind CSS 3              │
│   @xyflow/react (node editor) · shadcn/ui · Radix UI · Lucide   │
│                        porta 5173                                │
├──────────────────────────────────────────────────────────────────┤
│                         BACKEND                                  │
│   FastAPI · Python 3.11 · LangGraph StateGraph                  │
│   APScheduler · SQLAlchemy · Alembic · SQLite                   │
│                        porta 8000                                │
├──────────────────────────────────────────────────────────────────┤
│                         AI / ML                                  │
│   Claude Opus/Sonnet/Haiku · GPT-4.1 · DeepSeek                │
│   Gemini · Groq · xAI Grok · GigaChat · Ollama (locale)        │
│   stable-baselines3 · ChromaDB (vector store) · PyTorch         │
├──────────────────────────────────────────────────────────────────┤
│                         DATA SOURCES                             │
│   Financial Datasets API · Polygon.io · Unusual Whales          │
│   SEC EDGAR (8-K / 10-Q) · Dark Pool (Polygon TRF)             │
└──────────────────────────────────────────────────────────────────┘
```

### 🗄️ Database Schema

```
SQLite  (SQLAlchemy + Alembic migrations)
│
├── HedgeFundFlow           — configurazioni flow salvati dall'UI
├── HedgeFundFlowRun        — storico run eseguiti
├── HedgeFundFlowRunCycle   — cicli per ogni run
│
├── GlobalRegimeCache       — cache regime APEX (aggiornata ogni ora)
├── SwarmAgentWeight        — pesi agenti per regime di mercato
├── ApexSignal              — segnali APEX storicizzati
├── DrlExperience           — experience buffer per training PPO offline
│
└── [Learning Tables]       — HMM regime detector, Bayesian Kelly,
                              HRP portfolio, memory_system, walk-forward
```

---

## 🛠️ Installazione / Installation

### Prerequisiti / Prerequisites

- **Python** 3.11+
- **Node.js** 18+
- **Poetry** (gestore dipendenze Python)
- Almeno una **API key LLM** (OpenAI, Anthropic, ecc.)

### 1. Clona il Repository / Clone the Repository

```bash
git clone https://github.com/DennisEmp/LLM_Hedge_Fund.git
cd LLM_Hedge_Fund
```

### 2. Configura le API Key / Configure API Keys

```bash
cp .env.example .env
```

Apri `.env` e configura le chiavi / Open `.env` and set the keys:

```env
# ── LLM PROVIDERS (almeno uno obbligatorio / at least one required) ──
OPENAI_API_KEY=your-openai-api-key
ANTHROPIC_API_KEY=your-anthropic-api-key
DEEPSEEK_API_KEY=your-deepseek-api-key
GROQ_API_KEY=your-groq-api-key
GOOGLE_API_KEY=your-google-api-key
XAI_API_KEY=your-xai-api-key
GIGACHAT_API_KEY=your-gigachat-api-key

# ── FINANCIAL DATA ──
# Gratis per AAPL, GOOGL, MSFT, NVDA, TSLA
# Free for AAPL, GOOGL, MSFT, NVDA, TSLA
FINANCIAL_DATASETS_API_KEY=your-financial-datasets-api-key

# ── MARKET DATA (per pipeline APEX) ──
POLYGON_API_KEY=your-polygon-api-key
```

### 3. Installa le Dipendenze / Install Dependencies

```bash
# Backend
poetry install

# Frontend
cd app/frontend
npm install
cd ../..
```

### 4. Inizializza il Database / Initialize Database

```bash
poetry run alembic upgrade head
```

---

## 🚀 Come Eseguire / How to Run

### ⌨️ CLI — Command Line Interface

#### Analisi base / Basic analysis
```bash
poetry run python src/main.py --ticker AAPL,MSFT,NVDA
```

#### Con modello specifico / With specific model
```bash
poetry run python src/main.py --ticker AAPL,MSFT,NVDA \
  --model claude-sonnet-4-6 \
  --model-provider anthropic
```

#### Con LLM locale Ollama / With local Ollama LLM
```bash
poetry run python src/main.py --ticker AAPL,MSFT,NVDA --ollama
```

#### Con intervallo di date / With date range
```bash
poetry run python src/main.py --ticker AAPL,MSFT,NVDA \
  --start-date 2024-01-01 --end-date 2024-06-01
```

#### Backtesting
```bash
poetry run backtester --ticker AAPL,MSFT,NVDA \
  --start-date 2023-01-01 --end-date 2024-01-01
```

**Esempio output backtester / Backtester output example:**
```
┌─────────────────────────────────────────────────────┐
│                  BACKTEST RESULTS                   │
├──────────────────────┬──────────────────────────────┤
│ Sharpe Ratio         │ 1.84                         │
│ Sortino Ratio        │ 2.31                         │
│ Max Drawdown         │ -12.4%                       │
│ Total Return         │ +34.7%                       │
│ Win Rate             │ 58.3%                        │
└──────────────────────┴──────────────────────────────┘
```

### 🖥️ Web Application (Raccomandato / Recommended)

```bash
# Metodo 1 — Script automatico Windows
start.bat

# Metodo 2 — Docker
cd docker && docker-compose up

# Metodo 3 — Manuale
# Terminal 1:
poetry run uvicorn app.backend.main:app --reload --port 8000
# Terminal 2:
cd app/frontend && npm run dev
```

Apri il browser su / Open browser at: **http://localhost:5173**

### 🔌 REST API

Documentazione interattiva / Interactive docs:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

| Endpoint | Metodo | Descrizione |
|----------|--------|-------------|
| `/apex/analyze` | POST | Avvia pipeline APEX completa |
| `/apex/regime` | GET | Regime di mercato corrente |
| `/hedge-fund/run` | POST | Analisi con agenti selezionati |
| `/flows` | GET/POST | Gestione configurazioni flow |
| `/flow-runs` | GET | Storico delle run |
| `/learning/status` | GET | Stato sistema di apprendimento |
| `/health` | GET | Health check sistema |

---

## 🤖 Agenti Disponibili / Available Agents

### 💎 Value Investors

| Agente | Filosofia | Segnale Chiave |
|--------|-----------|----------------|
| **Warren Buffett** | Wonderful companies at fair prices | FCF, Moat, ROIC, Capex |
| **Ben Graham** | Margin of safety, net-net | Graham Number, P/B, Current Ratio |
| **Charlie Munger** | Mental models, moat qualitativo | ROIC, R&D, 10 anni annual |
| **Aswath Damodaran** | Story + Numbers, disciplined valuation | DCF, CAPM, FCFF |
| **Mohnish Pabrai** | Dhandho — heads I win, tails I don't lose much | FCF yield, upside 2-3× |
| **Phil Fisher** | Scuttlebutt — R&D, management quality | Crescita lungo termine |
| **Peter Lynch** | GARP, ten-baggers in everyday businesses | PEG ratio, insider trades |
| **Bill Ackman** | Activism, brand moat, long-term view | Long-term FCF, moat brand |
| **Rakesh Jhunjhunwala** | Macro + high-growth India-style | EPS/EBIT growth |

### 📡 Macro & Contrarian

| Agente | Filosofia | Segnale Chiave |
|--------|-----------|----------------|
| **Nassim Taleb** | Antifragility, tail risk, barbell strategy | Volatility skew, debt fragility |
| **Michael Burry** | Deep value contrarian, shorting overvalued | Contrarian signals, 1yr lookback |
| **Stanley Druckenmiller** | Asymmetric risk-reward, macro trend | Momentum, macro trend |
| **Cathie Wood** | Disruptive tech: AI/robotics/genomics/fintech | TAM, 5-year growth potential |

### 🔬 Specialist Analysts

| Agente | Input | Metodo |
|--------|-------|--------|
| **Fundamentals** | Metriche TTM | ROE, P/E, margini, liquidity — no LLM |
| **Technicals** | Prezzi storici | RSI, MACD, BB, ATR, VWAP, EMA — no LLM |
| **Valuation** | Metrics + market cap | DCF, multipli, crescita, net asset — no LLM |
| **Sentiment** | Insider trades + news | Buy/sell pressure — no LLM |
| **News Sentiment** | Articoli news | LLM classification → positive/negative/neutral |

### 🛡️ Agenti di Sistema

| Agente | Funzione | Note |
|--------|---------|------|
| **Growth Agent** | Revenue/EPS growth quantitativo | No LLM, puro calcolo |
| **Edgar Analyst** | SEC EDGAR 8-K/10-Q + Dark Pool + Form 4 | Claude Haiku per transcript |
| **Adversarial Agent** | Sfida consenso → confirm/weaken/override | `order=99`, sempre Claude Sonnet |
| **Risk Manager** | VaR, CVaR 1.5%, position limits, stress test | Monte Carlo |
| **Portfolio Manager** | Decisione finale, Kelly position sizing | Aggrega tutti i segnali |

---

## ⚙️ Configurazione Avanzata / Advanced Configuration

### Parametri APEX

```env
# Intervallo aggiornamento regime (default: 60 minuti)
APEX_REGIME_UPDATE_MINUTES=60

# Moltiplicatore Kelly (default: 0.4 = Kelly frazionale)
APEX_KELLY_MULTIPLIER=0.4

# Dimensione massima posizione (default: 2% del portfolio)
APEX_MAX_POSITION_PCT=0.02

# Minimo Risk:Reward ratio richiesto (default: 1.5)
APEX_MIN_RR_RATIO=1.5

# Soglia confidenza DRL per override (default: 0.55)
APEX_DRL_THRESHOLD=0.55

# Timeframe minimo analisi intraday (default: 15min)
APEX_MIN_TIMEFRAME=15min
```

### Provider LLM Supportati / Supported LLM Providers

| Provider | Modelli | Variabile .env |
|----------|---------|----------------|
| OpenAI | gpt-4.1, gpt-4o, gpt-4o-mini | `OPENAI_API_KEY` |
| Anthropic | claude-opus-4-6, claude-sonnet-4-6, claude-haiku | `ANTHROPIC_API_KEY` |
| DeepSeek | deepseek-chat, deepseek-reasoner | `DEEPSEEK_API_KEY` |
| Google | gemini-2.0-flash, gemini-1.5-pro | `GOOGLE_API_KEY` |
| Groq | llama-3.3-70b, mixtral-8x7b | `GROQ_API_KEY` |
| xAI | grok-2 | `XAI_API_KEY` |
| Ollama | llama3.1:8b, qualsiasi modello locale | *(no key required)* |
| OpenRouter | qualsiasi modello via OpenRouter | `OPENROUTER_API_KEY` |
| Azure OpenAI | gpt-4, gpt-35-turbo | `AZURE_OPENAI_API_KEY` + endpoint + deployment |

---

## 📁 Struttura del Progetto / Project Structure

```
LLM_Hedge_Fund/
│
├── src/                           # Core del sistema
│   ├── main.py                    # Entry point CLI
│   ├── agents/                    # 20 agenti analisti
│   │   ├── warren_buffett.py
│   │   ├── ben_graham.py
│   │   ├── adversarial_agent.py   # Agente sfidante (order=99)
│   │   ├── edgar_analyst.py       # SEC + Dark Pool
│   │   ├── risk_manager.py
│   │   └── portfolio_manager.py
│   │
│   ├── apex/                      # Pipeline APEX 8-layer
│   │   ├── state.py               # ApexState (LangGraph StateGraph)
│   │   ├── apex_service.py        # Orchestratore APEX
│   │   ├── layer0/                # Global Regime Detector
│   │   ├── layer1/                # Analyst Swarm (6 agenti asyncio)
│   │   ├── layer2/                # Strategy Selector
│   │   ├── layer3/                # Debate Chamber (Bull vs Bear)
│   │   ├── layer4/                # Trader Agent (Kelly, no LLM)
│   │   ├── layer5/                # Risk Team (3× LLM + Monte Carlo)
│   │   ├── layer6/                # DRL Engine (PPO stable-baselines3)
│   │   └── layer7/                # Reflective Agent (ChromaDB)
│   │
│   ├── backtesting/               # Backtesting engine modulare
│   │   ├── engine.py              # BacktestEngine (versione refactored)
│   │   ├── metrics.py             # Sharpe, Sortino, MaxDrawdown
│   │   ├── trader.py              # Esecuzione simulata
│   │   └── portfolio.py           # Stato portfolio backtest
│   │
│   ├── learning/                  # Sistema di apprendimento continuo
│   │   ├── hmm_regime.py          # HMM regime detector
│   │   ├── bayesian_kelly.py      # Kelly bayesiano adattivo
│   │   ├── hrp_portfolio.py       # Hierarchical Risk Parity
│   │   ├── memory_system.py       # Sistema memoria
│   │   └── learning_loop.py       # Loop apprendimento
│   │
│   ├── tools/                     # Client API dati
│   │   ├── api.py                 # Financial Datasets API
│   │   ├── polygon_intraday.py    # Polygon.io (SPX bars, VIX)
│   │   ├── edgar.py               # SEC EDGAR 8-K/10-Q
│   │   ├── dark_pool.py           # Unusual Whales + Polygon TRF
│   │   ├── technical_indicators.py # RSI, MACD, BB, ATR, VWAP, EMA
│   │   └── monte_carlo.py         # VaR/CVaR, stress scenarios, Kelly
│   │
│   └── utils/
│       ├── llm.py                 # call_llm() — retry, JSON mode, memory context
│       └── analysts.py            # ANALYST_CONFIG — configurazione agenti
│
├── app/
│   ├── backend/                   # FastAPI server (porta 8000)
│   │   ├── main.py                # App entry point + APScheduler
│   │   └── routes/                # Router API
│   │       ├── apex.py            # /apex/*
│   │       ├── hedge_fund.py      # /hedge-fund/*
│   │       ├── flows.py           # /flows/*
│   │       ├── learning.py        # /learning/*
│   │       └── language_models.py # /language-models/*
│   │
│   └── frontend/                  # React + TypeScript (porta 5173)
│       └── src/
│           ├── components/        # Componenti UI
│           └── ...                # Flow editor, dashboard, config
│
├── data/
│   └── chromadb/                  # Vector store (apex_trades collection)
│
├── docker/                        # Docker Compose
│   ├── docker-compose.yml
│   └── Dockerfile
│
├── alembic/                       # Migrazioni database
├── tests/                         # Test suite
├── .env.example                   # Template variabili d'ambiente
├── pyproject.toml                 # Dipendenze Poetry
└── start.bat                      # Script avvio rapido Windows
```

---

## 🔒 Disclaimer

> **🇮🇹 Italiano**
> Questo progetto è sviluppato **esclusivamente per scopi educativi e di ricerca**.
> - Non è destinato al trading reale o agli investimenti finanziari
> - Non fornisce consigli di investimento né garanzie di rendimento
> - L'autore non si assume alcuna responsabilità per perdite finanziarie
> - Consultare un consulente finanziario autorizzato per decisioni di investimento
> - Le performance passate non indicano risultati futuri
> - I modelli LLM possono produrre output incorretti o fuorvianti
>
> *Usando questo software, accetti di usarlo esclusivamente per scopi di apprendimento e ricerca.*

> **🇬🇧 English**
> This project is developed **exclusively for educational and research purposes**.
> - Not intended for real trading or financial investment
> - No investment advice or performance guarantees are provided
> - The creator assumes no liability for any financial losses
> - Consult a licensed financial advisor for investment decisions
> - Past performance does not indicate future results
> - LLM models may produce incorrect or misleading outputs
>
> *By using this software, you agree to use it solely for learning and research purposes.*

---

<div align="center">

**Costruito con ❤️ per la ricerca sull'AI applicata alla finanza**

**Built with ❤️ for AI-in-finance research**

</div>

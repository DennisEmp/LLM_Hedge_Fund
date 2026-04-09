"""
APEX — Intraday Trading System

Multi-agent, multi-layer architecture for intraday trading signals.
Runs in parallel to the existing daily hedge fund system.

Layers:
  0 — Global Regime Detector (VIX + SPX-based, hourly background job)
  1 — Analyst Swarm (6 specialised agents in parallel)
  2 — Strategy Selector (Minervini / Gap&Go / VWAP / ORB / Tudor filter)
  3 — Debate Chamber (Bull vs Bear, 2 rounds, Facilitator verdict)
  4 — Trader Agent (entry / stop / target / Kelly sizing)
  5 — Risk Management Team (3 perspectives + correlation check)
  6 — DRL Engine (PPO via stable-baselines3, learns live)
  7 — Reflective Agent (post-trade analysis + ChromaDB vector memory)
"""

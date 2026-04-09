"""
src/learning — self-improving intelligence layer for the AI Hedge Fund.

Modules
-------
regime_detector   HMM-based per-ticker market regime detection
bayesian_tracker  Bayesian win-rate updater per ticker
kelly_dynamic     Kelly criterion sizing backed by live trade history
hrp               Hierarchical Risk Parity allocation (scipy, no external dep)
memory_system     Three-level hierarchical memory (short / working / long-term)
learning_loop     Async post-trade learning loop (reflection + rule extraction)
walkforward       Walk-forward validation with permutation test
"""

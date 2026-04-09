"""Add APEX intraday trading tables.

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-04-07

Tables added:
  - apex_global_regimes
  - apex_signals
  - apex_trades
  - drl_experiences
  - swarm_agent_weights
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import sqlite

revision = "b2c3d4e5f6a7"
down_revision = "a1b2c3d4e5f6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── apex_global_regimes ───────────────────────────────────────────────────
    op.create_table(
        "apex_global_regimes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("trend", sa.String(20), nullable=False),
        sa.Column("volatility_regime", sa.String(20), nullable=False),
        sa.Column("vix", sa.Float(), nullable=True),
        sa.Column("vix_percentile", sa.Float(), nullable=True),
        sa.Column("vix_direction", sa.String(10), nullable=True),
        sa.Column("trend_strength", sa.Float(), nullable=True),
        sa.Column("spx_price", sa.Float(), nullable=True),
        sa.Column("sma_20", sa.Float(), nullable=True),
        sa.Column("sma_50", sa.Float(), nullable=True),
        sa.Column("regime_metadata", sa.JSON(), nullable=True),
    )
    op.create_index("ix_apex_global_regimes_id", "apex_global_regimes", ["id"])

    # ── apex_signals ──────────────────────────────────────────────────────────
    op.create_table(
        "apex_signals",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("ticker", sa.String(20), nullable=False),
        sa.Column("timeframe", sa.String(10), nullable=False, server_default="15min"),
        sa.Column("global_regime_id", sa.Integer(),
                  sa.ForeignKey("apex_global_regimes.id"), nullable=True),
        sa.Column("swarm_reports", sa.JSON(), nullable=True),
        sa.Column("swarm_consensus", sa.JSON(), nullable=True),
        sa.Column("active_strategy", sa.String(50), nullable=True),
        sa.Column("strategy_params", sa.JSON(), nullable=True),
        sa.Column("debate_verdict", sa.JSON(), nullable=True),
        sa.Column("trade_proposal", sa.JSON(), nullable=True),
        sa.Column("risk_assessment", sa.JSON(), nullable=True),
        sa.Column("drl_signal", sa.JSON(), nullable=True),
        sa.Column("final_decision", sa.JSON(), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("was_blocked", sa.Boolean(), server_default=sa.false()),
        sa.Column("block_reason", sa.String(200), nullable=True),
    )
    op.create_index("ix_apex_signals_id", "apex_signals", ["id"])
    op.create_index("ix_apex_signals_ticker", "apex_signals", ["ticker"])

    # ── apex_trades ───────────────────────────────────────────────────────────
    op.create_table(
        "apex_trades",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("signal_id", sa.Integer(),
                  sa.ForeignKey("apex_signals.id"), nullable=True),
        sa.Column("ticker", sa.String(20), nullable=False),
        sa.Column("direction", sa.String(10), nullable=False),
        sa.Column("strategy", sa.String(50), nullable=True),
        sa.Column("regime_at_entry", sa.String(50), nullable=True),
        sa.Column("status", sa.String(20), nullable=False, server_default="open"),
        sa.Column("entry_date", sa.DateTime(timezone=True), nullable=True),
        sa.Column("exit_date", sa.DateTime(timezone=True), nullable=True),
        sa.Column("entry_price", sa.Float(), nullable=True),
        sa.Column("exit_price", sa.Float(), nullable=True),
        sa.Column("stop_price", sa.Float(), nullable=True),
        sa.Column("target1_price", sa.Float(), nullable=True),
        sa.Column("target2_price", sa.Float(), nullable=True),
        sa.Column("quantity", sa.Integer(), nullable=True),
        sa.Column("kelly_size", sa.Float(), nullable=True),
        sa.Column("realized_pnl", sa.Float(), nullable=True),
        sa.Column("realized_pnl_pct", sa.Float(), nullable=True),
        sa.Column("paper_trade", sa.Boolean(), server_default=sa.true()),
        sa.Column("exit_reason", sa.String(50), nullable=True),
    )
    op.create_index("ix_apex_trades_id", "apex_trades", ["id"])
    op.create_index("ix_apex_trades_ticker", "apex_trades", ["ticker"])
    op.create_index("ix_apex_trades_signal_id", "apex_trades", ["signal_id"])

    # ── drl_experiences ───────────────────────────────────────────────────────
    op.create_table(
        "drl_experiences",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("ticker", sa.String(20), nullable=False),
        sa.Column("regime", sa.String(20), nullable=True),
        sa.Column("state_vector", sa.JSON(), nullable=False),
        sa.Column("action", sa.Integer(), nullable=False),
        sa.Column("reward", sa.Float(), nullable=False),
        sa.Column("next_state_vector", sa.JSON(), nullable=True),
        sa.Column("done", sa.Boolean(), server_default=sa.false()),
        sa.Column("apex_trade_id", sa.Integer(),
                  sa.ForeignKey("apex_trades.id"), nullable=True),
    )
    op.create_index("ix_drl_experiences_id", "drl_experiences", ["id"])
    op.create_index("ix_drl_experiences_ticker", "drl_experiences", ["ticker"])

    # ── swarm_agent_weights ───────────────────────────────────────────────────
    op.create_table(
        "swarm_agent_weights",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("agent_name", sa.String(50), nullable=False),
        sa.Column("regime", sa.String(20), nullable=True),
        sa.Column("weight", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("accuracy", sa.Float(), nullable=False, server_default="0.5"),
        sa.Column("sample_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_correct", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_total", sa.Integer(), nullable=False, server_default="0"),
    )
    op.create_index("ix_swarm_agent_weights_id", "swarm_agent_weights", ["id"])
    op.create_index("ix_swarm_agent_weights_agent_name", "swarm_agent_weights", ["agent_name"])


def downgrade() -> None:
    op.drop_table("swarm_agent_weights")
    op.drop_table("drl_experiences")
    op.drop_table("apex_trades")
    op.drop_table("apex_signals")
    op.drop_table("apex_global_regimes")

"""Add learning intelligence tables.

Revision ID: a1b2c3d4e5f6
Revises: 1b1feba3d897
Create Date: 2026-04-07

Tables added:
  - closed_trades
  - bayesian_win_rates
  - market_regimes
  - long_term_memory
  - learning_reflections
  - agent_signal_accuracy
  - walkforward_results
"""
from alembic import op
import sqlalchemy as sa

revision = "a1b2c3d4e5f6"
down_revision = "1b1feba3d897"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # closed_trades
    op.create_table(
        "closed_trades",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("flow_run_id", sa.Integer(), sa.ForeignKey("hedge_fund_flow_runs.id"), nullable=True),
        sa.Column("ticker", sa.String(20), nullable=False),
        sa.Column("direction", sa.String(10), nullable=False),
        sa.Column("entry_date", sa.DateTime(timezone=True), nullable=False),
        sa.Column("exit_date", sa.DateTime(timezone=True), nullable=False),
        sa.Column("closed_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("entry_price", sa.Float(), nullable=False),
        sa.Column("exit_price", sa.Float(), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("realized_pnl", sa.Float(), nullable=False),
        sa.Column("realized_pnl_pct", sa.Float(), nullable=False),
        sa.Column("regime_at_entry", sa.String(20), nullable=True),
        sa.Column("analyst_signals_at_entry", sa.JSON(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_closed_trades_id", "closed_trades", ["id"])
    op.create_index("ix_closed_trades_ticker", "closed_trades", ["ticker"])

    # bayesian_win_rates
    op.create_table(
        "bayesian_win_rates",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("ticker", sa.String(20), nullable=False),
        sa.Column("alpha", sa.Float(), nullable=False, server_default="2.0"),
        sa.Column("beta", sa.Float(), nullable=False, server_default="2.0"),
        sa.Column("trade_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_updated", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("ticker"),
    )
    op.create_index("ix_bayesian_win_rates_id", "bayesian_win_rates", ["id"])
    op.create_index("ix_bayesian_win_rates_ticker", "bayesian_win_rates", ["ticker"])

    # market_regimes
    op.create_table(
        "market_regimes",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("ticker", sa.String(20), nullable=False),
        sa.Column("regime", sa.String(20), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("consecutive_sessions", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("last_updated", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("regime_params", sa.JSON(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("ticker"),
    )
    op.create_index("ix_market_regimes_id", "market_regimes", ["id"])
    op.create_index("ix_market_regimes_ticker", "market_regimes", ["ticker"])

    # long_term_memory
    op.create_table(
        "long_term_memory",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("domain", sa.String(50), nullable=False),
        sa.Column("ticker", sa.String(20), nullable=True),
        sa.Column("regime", sa.String(20), nullable=True),
        sa.Column("signal_context", sa.Text(), nullable=False),
        sa.Column("rule_text", sa.Text(), nullable=False),
        sa.Column("confidence_score", sa.Float(), nullable=False, server_default="0.5"),
        sa.Column("confirmation_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("last_confirmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("is_active", sa.Boolean(), server_default="1"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_long_term_memory_id", "long_term_memory", ["id"])
    op.create_index("ix_long_term_memory_domain", "long_term_memory", ["domain"])
    op.create_index("ix_long_term_memory_ticker", "long_term_memory", ["ticker"])

    # learning_reflections
    op.create_table(
        "learning_reflections",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("closed_trade_id", sa.Integer(), sa.ForeignKey("closed_trades.id"), nullable=False),
        sa.Column("reflection_text", sa.Text(), nullable=False),
        sa.Column("extracted_rules", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_learning_reflections_id", "learning_reflections", ["id"])
    op.create_index("ix_learning_reflections_closed_trade_id", "learning_reflections", ["closed_trade_id"])

    # agent_signal_accuracy
    op.create_table(
        "agent_signal_accuracy",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("closed_trade_id", sa.Integer(), sa.ForeignKey("closed_trades.id"), nullable=False),
        sa.Column("agent_id", sa.String(100), nullable=False),
        sa.Column("ticker", sa.String(20), nullable=False),
        sa.Column("signal_direction", sa.String(20), nullable=False),
        sa.Column("was_correct", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_agent_signal_accuracy_id", "agent_signal_accuracy", ["id"])
    op.create_index("ix_agent_signal_accuracy_agent_id", "agent_signal_accuracy", ["agent_id"])

    # walkforward_results
    op.create_table(
        "walkforward_results",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("flow_run_id", sa.Integer(), sa.ForeignKey("hedge_fund_flow_runs.id"), nullable=True),
        sa.Column("strategy_sharpe", sa.Float(), nullable=False),
        sa.Column("benchmark_sharpe_mean", sa.Float(), nullable=False),
        sa.Column("benchmark_sharpe_std", sa.Float(), nullable=False),
        sa.Column("p_value", sa.Float(), nullable=False),
        sa.Column("n_permutations", sa.Integer(), nullable=False, server_default="1000"),
        sa.Column("is_significant", sa.Boolean(), nullable=False),
        sa.Column("tickers", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_walkforward_results_id", "walkforward_results", ["id"])


def downgrade() -> None:
    op.drop_table("walkforward_results")
    op.drop_table("agent_signal_accuracy")
    op.drop_table("learning_reflections")
    op.drop_table("long_term_memory")
    op.drop_table("market_regimes")
    op.drop_table("bayesian_win_rates")
    op.drop_table("closed_trades")

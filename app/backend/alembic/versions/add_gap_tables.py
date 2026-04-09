"""Add Gap 1/2/3 tables: execution layer, meta-governance, calibration.

Revision ID: c3d4e5f6a7b8
Revises: b2c3d4e5f6a7
Create Date: 2026-04-09

Tables added:
  Gap 1 (Execution Layer):
    - fill_records

  Gap 2 (Meta-Governance):
    - agent_performance_records
    - governance_events

  Gap 3 (Overfitting/Calibration):
    - calibration_records
    - regime_validation_records
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import sqlite

revision = "c3d4e5f6a7b8"
down_revision = "b2c3d4e5f6a7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── fill_records ──────────────────────────────────────────────────────────
    op.create_table(
        "fill_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("ticker", sa.String(20), nullable=False, index=True),
        sa.Column("strategy", sa.String(50), nullable=True),
        sa.Column("direction", sa.String(10), nullable=False),
        sa.Column("quantity", sa.Integer, nullable=False),
        sa.Column("order_price", sa.Float, nullable=False),
        sa.Column("fill_price", sa.Float, nullable=False),
        sa.Column("vwap_benchmark", sa.Float, nullable=True),
        sa.Column("quality_score_bps", sa.Float, nullable=True),
        sa.Column("execution_efficiency_7d", sa.Float, nullable=True),
        sa.Column("slippage_bps", sa.Float, nullable=True),
        sa.Column("commission_cost", sa.Float, nullable=True),
        sa.Column("total_cost", sa.Float, nullable=True),
        sa.Column("execution_mode", sa.String(20), nullable=True),
    )

    # ── agent_performance_records ─────────────────────────────────────────────
    op.create_table(
        "agent_performance_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("agent_name", sa.String(100), nullable=False, index=True),
        sa.Column("signal_accuracy", sa.Float, nullable=True),
        sa.Column("rolling_sharpe_7d", sa.Float, nullable=True),
        sa.Column("rolling_sharpe_30d", sa.Float, nullable=True),
        sa.Column("ic", sa.Float, nullable=True),
        sa.Column("hit_rate", sa.Float, nullable=True),
        sa.Column("trade_count", sa.Integer, nullable=True),
    )

    # ── governance_events ─────────────────────────────────────────────────────
    op.create_table(
        "governance_events",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("agent_name", sa.String(100), nullable=False, index=True),
        sa.Column("action", sa.String(50), nullable=False),
        sa.Column("reason", sa.Text, nullable=True),
        sa.Column("old_weight", sa.Float, nullable=True),
        sa.Column("new_weight", sa.Float, nullable=True),
    )

    # ── calibration_records ───────────────────────────────────────────────────
    op.create_table(
        "calibration_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("agent_name", sa.String(100), nullable=False, index=True),
        sa.Column("stated_confidence", sa.Float, nullable=False),
        sa.Column("outcome", sa.Float, nullable=False),
        sa.Column("platt_a", sa.Float, nullable=True),
        sa.Column("platt_b", sa.Float, nullable=True),
        sa.Column("ece", sa.Float, nullable=True),
        sa.Column("sample_count", sa.Integer, nullable=True),
        sa.Column("is_coefficient_row", sa.Boolean, default=False),
    )

    # ── regime_validation_records ─────────────────────────────────────────────
    op.create_table(
        "regime_validation_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("backtest_name", sa.String(200), nullable=True),
        sa.Column("is_sharpe", sa.Float, nullable=True),
        sa.Column("oos_sharpe", sa.Float, nullable=True),
        sa.Column("overfit_ratio", sa.Float, nullable=True),
        sa.Column("overfit_warning", sa.Text, nullable=True),
        sa.Column("regime_coverage", sa.JSON, nullable=True),
        sa.Column("fold_results", sa.JSON, nullable=True),
        sa.Column("passed", sa.Boolean, nullable=False, server_default="1"),
    )


def downgrade() -> None:
    op.drop_table("regime_validation_records")
    op.drop_table("calibration_records")
    op.drop_table("governance_events")
    op.drop_table("agent_performance_records")
    op.drop_table("fill_records")

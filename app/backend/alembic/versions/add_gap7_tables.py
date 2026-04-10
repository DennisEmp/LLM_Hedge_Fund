"""Add Gap 7 tables: futures context, crypto regime, hedge suggestions.

Revision ID: e5f6a7b8c9d0
Revises: d4e5f6a7b8c9
Create Date: 2026-04-10

Tables added:
  Gap 7B (Futures Context):
    - futures_context_records

  Gap 7C (Crypto Regime):
    - crypto_regime_records

  Gap 7B companion (HedgeCalculator):
    - hedge_suggestion_records
"""
from alembic import op
import sqlalchemy as sa

revision = "e5f6a7b8c9d0"
down_revision = "d4e5f6a7b8c9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── futures_context_records ───────────────────────────────────────────────
    op.create_table(
        "futures_context_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        # ES (S&P 500)
        sa.Column("es_price", sa.Float, nullable=True),
        sa.Column("es_trend_4h", sa.String(20), nullable=True),
        sa.Column("globex_overnight_move", sa.Float, nullable=True),
        sa.Column("futures_premium", sa.Float, nullable=True),
        # NQ / CL / GC
        sa.Column("nq_price", sa.Float, nullable=True),
        sa.Column("nq_bias", sa.String(20), nullable=True),
        sa.Column("cl_price", sa.Float, nullable=True),
        sa.Column("cl_trend", sa.String(20), nullable=True),
        sa.Column("gc_price", sa.Float, nullable=True),
        sa.Column("gc_trend", sa.String(20), nullable=True),
        # Composite
        sa.Column("risk_on", sa.Boolean, nullable=True),
        sa.Column("overnight_bias", sa.String(20), nullable=True),
        sa.Column("macro_notes", sa.JSON, nullable=True),
    )

    # ── crypto_regime_records ─────────────────────────────────────────────────
    op.create_table(
        "crypto_regime_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("market_regime", sa.String(30), nullable=True),
        sa.Column("btc_dominance", sa.Float, nullable=True),
        sa.Column("btc_signal", sa.String(20), nullable=True),
        sa.Column("eth_signal", sa.String(20), nullable=True),
        sa.Column("funding_rate_btc", sa.Float, nullable=True),
        sa.Column("funding_rate_eth", sa.Float, nullable=True),
        sa.Column("regime_reasoning", sa.Text, nullable=True),
        sa.Column("raw_signals", sa.JSON, nullable=True),
    )

    # ── hedge_suggestion_records ──────────────────────────────────────────────
    op.create_table(
        "hedge_suggestion_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("instrument", sa.String(20), nullable=False),
        sa.Column("action", sa.String(10), nullable=False),
        sa.Column("contracts_needed", sa.Float, nullable=False),
        sa.Column("beta_excess", sa.Float, nullable=False),
        sa.Column("estimated_notional", sa.Float, nullable=False),
        sa.Column("reason", sa.Text, nullable=True),
    )


def downgrade() -> None:
    op.drop_table("hedge_suggestion_records")
    op.drop_table("crypto_regime_records")
    op.drop_table("futures_context_records")

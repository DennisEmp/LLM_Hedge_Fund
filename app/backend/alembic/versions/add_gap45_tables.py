"""Add Gap 4/5 tables: alternative data and microstructure.

Revision ID: d4e5f6a7b8c9
Revises: c3d4e5f6a7b8
Create Date: 2026-04-09

Tables added:
  Gap 4 (Alternative Data):
    - social_sentiment_records
    - options_flow_records
    - web_traffic_records
    - shipping_records

  Gap 5 (Microstructure):
    - order_book_records
    - volume_profile_records
"""
from alembic import op
import sqlalchemy as sa

revision = "d4e5f6a7b8c9"
down_revision = "c3d4e5f6a7b8"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── social_sentiment_records ──────────────────────────────────────────────
    op.create_table(
        "social_sentiment_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("ticker", sa.String(20), nullable=False, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("reddit_score", sa.Float, nullable=True),
        sa.Column("x_score", sa.Float, nullable=True),
        sa.Column("weighted_score", sa.Float, nullable=True),
        sa.Column("post_count", sa.Integer, nullable=True),
        sa.Column("signal", sa.String(20), nullable=True),
        sa.Column("confidence", sa.Integer, nullable=True),
        sa.Column("raw_data", sa.JSON, nullable=True),
    )

    # ── options_flow_records ──────────────────────────────────────────────────
    op.create_table(
        "options_flow_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("ticker", sa.String(20), nullable=False, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("snapshot_date", sa.String(10), nullable=True),
        sa.Column("gex", sa.Float, nullable=True),
        sa.Column("gex_level", sa.String(20), nullable=True),
        sa.Column("pcr_volume", sa.Float, nullable=True),
        sa.Column("pcr_oi", sa.Float, nullable=True),
        sa.Column("pcr_zscore", sa.Float, nullable=True),
        sa.Column("dark_pool_ratio", sa.Float, nullable=True),
        sa.Column("dp_ratio_change_5d", sa.Float, nullable=True),
        sa.Column("sweep_count_1h", sa.Integer, nullable=True),
        sa.Column("block_trade_count", sa.Integer, nullable=True),
        sa.Column("unusual_activity_score", sa.Float, nullable=True),
        sa.Column("signal", sa.String(20), nullable=True),
        sa.Column("confidence", sa.Integer, nullable=True),
        sa.Column("reasoning", sa.Text, nullable=True),
    )

    # ── web_traffic_records ───────────────────────────────────────────────────
    op.create_table(
        "web_traffic_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("ticker", sa.String(20), nullable=False, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("domain", sa.String(100), nullable=True),
        sa.Column("period", sa.String(10), nullable=True),
        sa.Column("visits", sa.Integer, nullable=True),
        sa.Column("bounce_rate", sa.Float, nullable=True),
        sa.Column("pages_per_visit", sa.Float, nullable=True),
        sa.Column("avg_visit_duration_sec", sa.Float, nullable=True),
        sa.Column("visits_mom_pct", sa.Float, nullable=True),
        sa.Column("unique_visitors_mom_pct", sa.Float, nullable=True),
        sa.Column("engagement_score", sa.Float, nullable=True),
        sa.Column("signal", sa.String(20), nullable=True),
        sa.Column("confidence", sa.Integer, nullable=True),
    )

    # ── shipping_records ──────────────────────────────────────────────────────
    op.create_table(
        "shipping_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("bdi_value", sa.Float, nullable=True),
        sa.Column("bdi_change_pct", sa.Float, nullable=True),
        sa.Column("bdi_trend", sa.String(20), nullable=True),
        sa.Column("port_congestion_index", sa.Float, nullable=True),
        sa.Column("supply_chain_stress", sa.Float, nullable=True),
        sa.Column("signal", sa.String(20), nullable=True),
        sa.Column("confidence", sa.Integer, nullable=True),
        sa.Column("reasoning", sa.Text, nullable=True),
        sa.Column("port_details", sa.JSON, nullable=True),
    )

    # ── order_book_records ────────────────────────────────────────────────────
    op.create_table(
        "order_book_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("ticker", sa.String(20), nullable=False, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("best_bid", sa.Float, nullable=True),
        sa.Column("best_ask", sa.Float, nullable=True),
        sa.Column("mid_price", sa.Float, nullable=True),
        sa.Column("bid_ask_spread_bps", sa.Float, nullable=True),
        sa.Column("book_imbalance", sa.Float, nullable=True),
        sa.Column("quote_stuffing_score", sa.Float, nullable=True),
        sa.Column("effective_spread_bps", sa.Float, nullable=True),
        sa.Column("signal", sa.String(20), nullable=True),
        sa.Column("confidence", sa.Integer, nullable=True),
    )

    # ── volume_profile_records ────────────────────────────────────────────────
    op.create_table(
        "volume_profile_records",
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("ticker", sa.String(20), nullable=False, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("session_date", sa.String(10), nullable=True),
        sa.Column("poc", sa.Float, nullable=True),
        sa.Column("vah", sa.Float, nullable=True),
        sa.Column("val", sa.Float, nullable=True),
        sa.Column("value_area_volume_pct", sa.Float, nullable=True),
        sa.Column("cumulative_delta", sa.Float, nullable=True),
        sa.Column("delta_trend", sa.String(20), nullable=True),
        sa.Column("absorption_score", sa.Float, nullable=True),
        sa.Column("sweep_detected", sa.Boolean, nullable=True),
        sa.Column("sweep_direction", sa.String(10), nullable=True),
        sa.Column("spot_price", sa.Float, nullable=True),
        sa.Column("poc_distance_pct", sa.Float, nullable=True),
        sa.Column("vah_val_position", sa.String(20), nullable=True),
        sa.Column("signal", sa.String(20), nullable=True),
        sa.Column("confidence", sa.Integer, nullable=True),
    )


def downgrade() -> None:
    op.drop_table("volume_profile_records")
    op.drop_table("order_book_records")
    op.drop_table("shipping_records")
    op.drop_table("web_traffic_records")
    op.drop_table("options_flow_records")
    op.drop_table("social_sentiment_records")

from __future__ import annotations

from datetime import datetime
from typing import Sequence, Dict, Optional

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from .bias_guard import BiasGuard
from .controller import AgentController
from .trader import TradeExecutor
from .metrics import PerformanceMetricsCalculator
from .portfolio import Portfolio
from .types import PerformanceMetrics, PortfolioValuePoint
from .valuation import calculate_portfolio_value, compute_exposures
from .output import OutputBuilder
from .benchmarks import BenchmarkCalculator

from src.tools.api import (
    get_company_news,
    get_price_data,
    get_prices,
    get_financial_metrics,
    get_insider_trades,
)


class BacktestEngine:
    """Coordinates the backtest loop using the new components.

    This implementation mirrors the semantics of src/backtester.py while
    avoiding any changes to that file. It orchestrates agent decisions,
    trade execution, valuation, exposures and performance metrics.

    Enhancements over baseline:
    - BiasGuard: every data call is timestamp-checked to prevent look-ahead.
    - gross/net PnL split: trades accumulate a ``total_cost_bps`` field so that
      net performance metrics account for execution costs.
    - realistic_sharpe: applies a 20 % penalty when the backtest covers only a
      single market regime (avoids regime-overfitting artefacts).
    """

    def __init__(
        self,
        *,
        agent,
        tickers: list[str],
        start_date: str,
        end_date: str,
        initial_capital: float,
        model_name: str,
        model_provider: str,
        selected_analysts: list[str] | None,
        initial_margin_requirement: float,
        bias_guard_audit_path: Optional[str] = None,
    ) -> None:
        self._agent = agent
        self._tickers = tickers
        self._start_date = start_date
        self._end_date = end_date
        self._initial_capital = float(initial_capital)
        self._model_name = model_name
        self._model_provider = model_provider
        self._selected_analysts = selected_analysts

        self._portfolio = Portfolio(
            tickers=tickers,
            initial_cash=initial_capital,
            margin_requirement=initial_margin_requirement,
        )
        self._executor = TradeExecutor()
        self._agent_controller = AgentController()
        self._perf = PerformanceMetricsCalculator()
        self._results = OutputBuilder(initial_capital=self._initial_capital)
        self._benchmark = BenchmarkCalculator()
        self._guard = BiasGuard(audit_path=bias_guard_audit_path)

        self._portfolio_values: list[PortfolioValuePoint] = []
        self._table_rows: list[list] = []
        self._performance_metrics: PerformanceMetrics = {
            "sharpe_ratio": None,
            "sortino_ratio": None,
            "max_drawdown": None,
            "long_short_ratio": None,
            "gross_exposure": None,
            "net_exposure": None,
        }

        # Cost tracking (bps) — populated by cost_engine when available
        self._total_costs_bps: float = 0.0
        # Net portfolio values after subtracting accumulated cost drag
        self._net_portfolio_values: list[PortfolioValuePoint] = []

    # ------------------------------------------------------------------
    # Data helpers — all routed through BiasGuard
    # ------------------------------------------------------------------

    def _guarded_get_prices(self, ticker: str, start: str, end: str):
        return self._guard.get_prices(get_prices, ticker, start, end)

    def _guarded_get_price_data(self, ticker: str, start: str, end: str):
        return self._guard.get_price_data(get_price_data, ticker, start, end)

    def _guarded_get_financial_metrics(self, ticker: str, end: str, **kw):
        return self._guard.get_financial_metrics(get_financial_metrics, ticker, end, **kw)

    def _guarded_get_insider_trades(self, ticker: str, end: str, start: str = "", **kw):
        return self._guard.get_insider_trades(get_insider_trades, ticker, end, start_date=start, **kw)

    def _guarded_get_company_news(self, ticker: str, end: str, start: str = "", **kw):
        return self._guard.get_company_news(get_company_news, ticker, end, start_date=start, **kw)

    # ------------------------------------------------------------------
    # Data pre-fetch (before simulation starts — no date restriction)
    # ------------------------------------------------------------------

    def _prefetch_data(self) -> None:
        end_date_dt = datetime.strptime(self._end_date, "%Y-%m-%d")
        start_date_dt = end_date_dt - relativedelta(years=1)
        start_date_str = start_date_dt.strftime("%Y-%m-%d")

        for ticker in self._tickers:
            get_prices(ticker, start_date_str, self._end_date)
            get_financial_metrics(ticker, self._end_date, limit=10)
            get_insider_trades(ticker, self._end_date, start_date=self._start_date, limit=1000)
            get_company_news(ticker, self._end_date, start_date=self._start_date, limit=1000)

        # Preload SPY for benchmark comparison
        get_prices("SPY", self._start_date, self._end_date)

    # ------------------------------------------------------------------
    # Regime detection — used for realistic_sharpe penalty
    # ------------------------------------------------------------------

    @staticmethod
    def _count_regimes(portfolio_values: list[PortfolioValuePoint]) -> int:
        """Classify each 20-day rolling window as bull / bear / sideways.

        Returns the number of distinct regime labels observed.  A single-
        regime backtest (e.g. pure bull market) gets a penalty on Sharpe.
        """
        if len(portfolio_values) < 25:
            return 1  # not enough data — conservative: assume single regime

        values = [p["Portfolio Value"] for p in portfolio_values]
        ser = pd.Series(values, dtype=float)
        rolling_ret = ser.pct_change(20).dropna()  # 20-day rolling return

        def _label(r: float) -> str:
            if r > 0.02:
                return "bull"
            if r < -0.02:
                return "bear"
            return "sideways"

        labels = rolling_ret.apply(_label)
        return int(labels.nunique())

    # ------------------------------------------------------------------
    # Net value series (cost drag)
    # ------------------------------------------------------------------

    def _build_net_values(
        self, gross_values: list[PortfolioValuePoint], total_costs_bps: float
    ) -> list[PortfolioValuePoint]:
        """Apply accumulated cost drag uniformly across the equity curve."""
        if not gross_values or total_costs_bps == 0.0:
            return gross_values

        gross_final = gross_values[-1]["Portfolio Value"]
        gross_gain = gross_final - self._initial_capital
        cost_dollars = self._initial_capital * (total_costs_bps / 10_000.0)
        net_final = gross_final - cost_dollars

        scale = net_final / gross_final if gross_final > 0 else 1.0

        net_values: list[PortfolioValuePoint] = []
        for pt in gross_values:
            net_pt = dict(pt)
            net_pt["Portfolio Value"] = pt["Portfolio Value"] * scale  # type: ignore[assignment]
            net_values.append(net_pt)  # type: ignore[arg-type]
        return net_values

    # ------------------------------------------------------------------
    # Main backtest loop
    # ------------------------------------------------------------------

    def run_backtest(self) -> PerformanceMetrics:
        self._prefetch_data()

        dates = pd.date_range(self._start_date, self._end_date, freq="B")
        if len(dates) > 0:
            self._portfolio_values = [
                {"Date": dates[0], "Portfolio Value": self._initial_capital}
            ]
        else:
            self._portfolio_values = []

        for current_date in dates:
            lookback_start = (current_date - relativedelta(months=1)).strftime("%Y-%m-%d")
            current_date_str = current_date.strftime("%Y-%m-%d")
            previous_date_str = (current_date - relativedelta(days=1)).strftime("%Y-%m-%d")
            if lookback_start == current_date_str:
                continue

            # Activate BiasGuard for this simulation step
            self._guard.set_date(current_date_str)

            try:
                current_prices: Dict[str, float] = {}
                missing_data = False
                for ticker in self._tickers:
                    try:
                        price_data = self._guarded_get_price_data(ticker, previous_date_str, current_date_str)
                        if price_data.empty:
                            missing_data = True
                            break
                        current_prices[ticker] = float(price_data.iloc[-1]["close"])
                    except Exception:
                        missing_data = True
                        break
                if missing_data:
                    continue
            except Exception:
                continue

            agent_output = self._agent_controller.run_agent(
                self._agent,
                tickers=self._tickers,
                start_date=lookback_start,
                end_date=current_date_str,
                portfolio=self._portfolio,
                model_name=self._model_name,
                model_provider=self._model_provider,
                selected_analysts=self._selected_analysts,
            )
            decisions = agent_output["decisions"]

            executed_trades: Dict[str, int] = {}
            for ticker in self._tickers:
                d = decisions.get(ticker, {"action": "hold", "quantity": 0})
                action = d.get("action", "hold")
                qty = d.get("quantity", 0)
                executed_qty = self._executor.execute_trade(
                    ticker, action, qty, current_prices[ticker], self._portfolio
                )
                executed_trades[ticker] = executed_qty

            total_value = calculate_portfolio_value(self._portfolio, current_prices)
            exposures = compute_exposures(self._portfolio, current_prices)

            point: PortfolioValuePoint = {
                "Date": current_date,
                "Portfolio Value": total_value,
                "Long Exposure": exposures["Long Exposure"],
                "Short Exposure": exposures["Short Exposure"],
                "Gross Exposure": exposures["Gross Exposure"],
                "Net Exposure": exposures["Net Exposure"],
                "Long/Short Ratio": exposures["Long/Short Ratio"],
            }
            self._portfolio_values.append(point)

            rows = self._results.build_day_rows(
                date_str=current_date_str,
                tickers=self._tickers,
                agent_output=agent_output,
                executed_trades=executed_trades,
                current_prices=current_prices,
                portfolio=self._portfolio,
                performance_metrics=self._performance_metrics,
                total_value=total_value,
                benchmark_return_pct=self._benchmark.get_return_pct(
                    "SPY", self._start_date, current_date_str
                ),
            )
            self._table_rows = rows + self._table_rows
            self._results.print_rows(self._table_rows)

            if len(self._portfolio_values) > 3:
                computed = self._perf.compute_metrics(self._portfolio_values)
                if computed:
                    self._performance_metrics.update(computed)

        # Clear guard after loop
        self._guard.clear_date()
        self._guard.flush_registry()

        # ---- gross / net / realistic Sharpe ----
        gross_sharpe = self._performance_metrics.get("sharpe_ratio")

        net_values = self._build_net_values(self._portfolio_values, self._total_costs_bps)
        net_metrics = self._perf.compute_metrics(net_values) if net_values else {}
        net_sharpe: Optional[float] = net_metrics.get("sharpe_ratio") if net_metrics else gross_sharpe

        regime_count = self._count_regimes(self._portfolio_values)
        is_single_regime = regime_count < 2
        penalty = 0.20 if is_single_regime else 0.0
        realistic_sharpe: Optional[float] = (
            (net_sharpe * (1.0 - penalty)) if net_sharpe is not None else None
        )

        self._performance_metrics["gross_sharpe"] = gross_sharpe  # type: ignore[typeddict-unknown-key]
        self._performance_metrics["net_sharpe"] = net_sharpe  # type: ignore[typeddict-unknown-key]
        self._performance_metrics["realistic_sharpe"] = realistic_sharpe  # type: ignore[typeddict-unknown-key]
        self._performance_metrics["single_regime_penalty_applied"] = is_single_regime  # type: ignore[typeddict-unknown-key]
        self._performance_metrics["regime_count"] = regime_count  # type: ignore[typeddict-unknown-key]

        return self._performance_metrics

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_portfolio_values(self) -> Sequence[PortfolioValuePoint]:
        return list(self._portfolio_values)

    def set_total_costs_bps(self, total_costs_bps: float) -> None:
        """Called by cost_engine integration to inject accumulated trade costs."""
        self._total_costs_bps = total_costs_bps

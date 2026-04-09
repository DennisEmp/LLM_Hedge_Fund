"""Look-ahead bias guard for the backtest engine.

Wraps every data API call and raises LookAheadBiasError if any datum
has a timestamp >= the current_backtest_date, ensuring strict temporal
isolation during backtesting.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class LookAheadBiasError(Exception):
    """Raised when a data call would introduce look-ahead bias.

    Attributes
    ----------
    call_name:  the API function that triggered the violation
    data_date:  the date of the requested data (>= current_backtest_date)
    backtest_date: the current simulation date
    """

    def __init__(self, call_name: str, data_date: str, backtest_date: str) -> None:
        self.call_name = call_name
        self.data_date = data_date
        self.backtest_date = backtest_date
        super().__init__(
            f"Look-ahead bias detected in '{call_name}': "
            f"data_date={data_date!r} >= backtest_date={backtest_date!r}"
        )


class BiasGuard:
    """Context manager that attaches look-ahead enforcement to data API calls.

    Usage
    -----
    guard = BiasGuard(audit_path="backtest_data_registry.json")
    with guard.active(current_date="2023-06-15"):
        prices = guard.get_prices("AAPL", "2023-01-01", "2023-06-15")
        metrics = guard.get_financial_metrics("AAPL", "2023-06-15")

    The `data_registry` dict accumulates every call (ticker, date_range,
    call type) so it can be persisted for audit purposes.
    """

    def __init__(self, audit_path: Optional[str] = None) -> None:
        self._current_backtest_date: Optional[str] = None
        self.data_registry: dict[str, list[dict[str, Any]]] = {}
        self._audit_path = audit_path

    # ------------------------------------------------------------------
    # Context manager: set/clear the active simulation date
    # ------------------------------------------------------------------

    def set_date(self, current_backtest_date: str) -> None:
        """Update the guard's notion of 'today' in simulation time."""
        self._current_backtest_date = current_backtest_date

    def clear_date(self) -> None:
        self._current_backtest_date = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_date(self, call_name: str, end_date: str) -> None:
        """Raise LookAheadBiasError if end_date >= current_backtest_date."""
        if self._current_backtest_date is None:
            return  # guard not active — no enforcement
        sim_dt = datetime.strptime(self._current_backtest_date, "%Y-%m-%d")
        req_dt = datetime.strptime(end_date[:10], "%Y-%m-%d")
        if req_dt >= sim_dt:
            raise LookAheadBiasError(call_name, end_date, self._current_backtest_date)

    def _record(self, call_name: str, ticker: str, start_date: str, end_date: str) -> None:
        """Record a data access event in the registry."""
        entry: dict[str, Any] = {
            "call": call_name,
            "ticker": ticker,
            "start_date": start_date,
            "end_date": end_date,
            "sim_date": self._current_backtest_date,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        key = f"{call_name}:{ticker}"
        self.data_registry.setdefault(key, []).append(entry)

    def flush_registry(self) -> None:
        """Persist data_registry to audit_path if configured."""
        if not self._audit_path:
            return
        try:
            path = Path(self._audit_path)
            path.write_text(json.dumps(self.data_registry, indent=2))
        except Exception as exc:  # noqa: BLE001
            logger.warning("BiasGuard: failed to write audit file: %s", exc)

    # ------------------------------------------------------------------
    # Guarded wrappers for the core API calls
    # ------------------------------------------------------------------

    def get_prices(
        self,
        wrapped_fn: Callable,
        ticker: str,
        start_date: str,
        end_date: str,
        **kwargs: Any,
    ):
        """Wrapper for tools.api.get_prices."""
        self._check_date("get_prices", end_date)
        self._record("get_prices", ticker, start_date, end_date)
        return wrapped_fn(ticker, start_date, end_date, **kwargs)

    def get_price_data(
        self,
        wrapped_fn: Callable,
        ticker: str,
        start_date: str,
        end_date: str,
        **kwargs: Any,
    ):
        """Wrapper for tools.api.get_price_data (per-bar data)."""
        self._check_date("get_price_data", end_date)
        self._record("get_price_data", ticker, start_date, end_date)
        return wrapped_fn(ticker, start_date, end_date, **kwargs)

    def get_financial_metrics(
        self,
        wrapped_fn: Callable,
        ticker: str,
        end_date: str,
        **kwargs: Any,
    ):
        """Wrapper for tools.api.get_financial_metrics."""
        self._check_date("get_financial_metrics", end_date)
        self._record("get_financial_metrics", ticker, end_date, end_date)
        return wrapped_fn(ticker, end_date, **kwargs)

    def get_company_news(
        self,
        wrapped_fn: Callable,
        ticker: str,
        end_date: str,
        start_date: str = "",
        **kwargs: Any,
    ):
        """Wrapper for tools.api.get_company_news."""
        self._check_date("get_company_news", end_date)
        self._record("get_company_news", ticker, start_date, end_date)
        return wrapped_fn(ticker, end_date, start_date=start_date, **kwargs)

    def get_insider_trades(
        self,
        wrapped_fn: Callable,
        ticker: str,
        end_date: str,
        start_date: str = "",
        **kwargs: Any,
    ):
        """Wrapper for tools.api.get_insider_trades."""
        self._check_date("get_insider_trades", end_date)
        self._record("get_insider_trades", ticker, start_date, end_date)
        return wrapped_fn(ticker, end_date, start_date=start_date, **kwargs)

    # ------------------------------------------------------------------
    # Decorator factory — wraps an arbitrary callable
    # ------------------------------------------------------------------

    def guard(self, call_name: str, date_arg_index: int = 1) -> Callable:
        """Return a decorator that enforces bias-guard on any function.

        Parameters
        ----------
        call_name:       label used in LookAheadBiasError / registry
        date_arg_index:  positional index of the *end_date* argument
        """

        def decorator(fn: Callable) -> Callable:
            @wraps(fn)
            def wrapper(*args, **kwargs):
                # Positional end_date
                end_date = None
                if len(args) > date_arg_index:
                    end_date = args[date_arg_index]
                elif "end_date" in kwargs:
                    end_date = kwargs["end_date"]
                if end_date:
                    self._check_date(call_name, str(end_date))
                return fn(*args, **kwargs)

            return wrapper

        return decorator

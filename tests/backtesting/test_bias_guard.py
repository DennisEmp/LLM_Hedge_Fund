"""Unit tests for src/backtesting/bias_guard.py."""
import pytest

from src.backtesting.bias_guard import BiasGuard, LookAheadBiasError


# ---------------------------------------------------------------------------
# LookAheadBiasError
# ---------------------------------------------------------------------------

def test_look_ahead_bias_error_message():
    err = LookAheadBiasError("get_prices", "2023-06-15", "2023-06-14")
    assert "get_prices" in str(err)
    assert "2023-06-15" in str(err)
    assert "2023-06-14" in str(err)


# ---------------------------------------------------------------------------
# BiasGuard — date enforcement
# ---------------------------------------------------------------------------

def test_guard_inactive_when_no_date():
    guard = BiasGuard()
    # No date set → no enforcement
    guard._check_date("get_prices", "2099-01-01")  # should not raise


def test_guard_raises_when_data_equals_current_date():
    guard = BiasGuard()
    guard.set_date("2023-06-15")
    with pytest.raises(LookAheadBiasError):
        guard._check_date("get_prices", "2023-06-15")  # same day = look-ahead


def test_guard_raises_when_data_after_current_date():
    guard = BiasGuard()
    guard.set_date("2023-06-14")
    with pytest.raises(LookAheadBiasError):
        guard._check_date("get_prices", "2023-06-15")


def test_guard_passes_when_data_before_current_date():
    guard = BiasGuard()
    guard.set_date("2023-06-15")
    guard._check_date("get_prices", "2023-06-14")  # should not raise


def test_guard_clear_date_disables_enforcement():
    guard = BiasGuard()
    guard.set_date("2023-06-15")
    guard.clear_date()
    guard._check_date("get_prices", "2023-06-15")  # after clear → no enforcement


# ---------------------------------------------------------------------------
# BiasGuard — data registry
# ---------------------------------------------------------------------------

def test_record_populates_registry():
    guard = BiasGuard()
    guard.set_date("2023-06-15")
    guard._record("get_prices", "AAPL", "2023-01-01", "2023-06-14")

    assert "get_prices:AAPL" in guard.data_registry
    entries = guard.data_registry["get_prices:AAPL"]
    assert len(entries) == 1
    assert entries[0]["ticker"] == "AAPL"
    assert entries[0]["end_date"] == "2023-06-14"


def test_multiple_records_accumulate():
    guard = BiasGuard()
    guard.set_date("2023-06-15")
    guard._record("get_prices", "AAPL", "2023-01-01", "2023-06-10")
    guard._record("get_prices", "AAPL", "2023-01-01", "2023-06-12")

    assert len(guard.data_registry["get_prices:AAPL"]) == 2


# ---------------------------------------------------------------------------
# BiasGuard — wrapper methods
# ---------------------------------------------------------------------------

def test_get_prices_wrapper_calls_fn_and_checks():
    guard = BiasGuard()
    guard.set_date("2023-06-15")

    calls = []

    def mock_get_prices(ticker, start, end):
        calls.append((ticker, start, end))
        return "data"

    result = guard.get_prices(mock_get_prices, "AAPL", "2023-01-01", "2023-06-14")
    assert result == "data"
    assert calls == [("AAPL", "2023-01-01", "2023-06-14")]


def test_get_prices_wrapper_blocks_future_data():
    guard = BiasGuard()
    guard.set_date("2023-06-14")

    def mock_fn(ticker, start, end):
        return "data"

    with pytest.raises(LookAheadBiasError):
        guard.get_prices(mock_fn, "AAPL", "2023-01-01", "2023-06-15")


def test_get_financial_metrics_wrapper():
    guard = BiasGuard()
    guard.set_date("2023-06-15")
    called = {}

    def mock_fn(ticker, end_date, limit=10):
        called["ticker"] = ticker
        called["end"] = end_date
        return []

    guard.get_financial_metrics(mock_fn, "MSFT", "2023-06-14", limit=5)
    assert called["ticker"] == "MSFT"
    assert called["end"] == "2023-06-14"


def test_get_company_news_wrapper():
    guard = BiasGuard()
    guard.set_date("2023-06-15")

    def mock_fn(ticker, end_date, start_date="", limit=100):
        return []

    guard.get_company_news(mock_fn, "AAPL", "2023-06-14", start_date="2023-01-01")


# ---------------------------------------------------------------------------
# BiasGuard — decorator
# ---------------------------------------------------------------------------

def test_guard_decorator():
    guard = BiasGuard()
    guard.set_date("2023-06-15")

    @guard.guard("test_fn", date_arg_index=1)
    def my_fn(ticker, end_date):
        return f"ok:{end_date}"

    result = my_fn("AAPL", "2023-06-14")
    assert result == "ok:2023-06-14"


def test_guard_decorator_raises_on_future():
    guard = BiasGuard()
    guard.set_date("2023-06-14")

    @guard.guard("test_fn", date_arg_index=1)
    def my_fn(ticker, end_date):
        return "ok"

    with pytest.raises(LookAheadBiasError):
        my_fn("AAPL", "2023-06-15")


# ---------------------------------------------------------------------------
# BiasGuard — audit file flush (smoke test)
# ---------------------------------------------------------------------------

def test_flush_registry_writes_file(tmp_path):
    audit_file = tmp_path / "audit.json"
    guard = BiasGuard(audit_path=str(audit_file))
    guard.set_date("2023-06-15")
    guard._record("get_prices", "AAPL", "2023-01-01", "2023-06-14")
    guard.flush_registry()

    assert audit_file.exists()
    import json
    data = json.loads(audit_file.read_text())
    assert "get_prices:AAPL" in data

import asyncio
import json
import logging
import re
from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph

from app.backend.services.agent_service import create_agent_function
from src.agents.portfolio_manager import portfolio_management_agent
from src.agents.risk_manager import risk_management_agent
from src.agents.adversarial_agent import adversarial_agent
from src.main import start
from src.utils.analysts import ANALYST_CONFIG
from src.graph.state import AgentState

logger = logging.getLogger(__name__)


def extract_base_agent_key(unique_id: str) -> str:
    """
    Extract the base agent key from a unique node ID.
    
    Args:
        unique_id: The unique node ID with suffix (e.g., "warren_buffett_abc123")
    
    Returns:
        The base agent key (e.g., "warren_buffett")
    """
    # For agent nodes, remove the last underscore and 6-character suffix
    parts = unique_id.split('_')
    if len(parts) >= 2:
        last_part = parts[-1]
        # If the last part is a 6-character alphanumeric string, it's likely our suffix
        if len(last_part) == 6 and re.match(r'^[a-z0-9]+$', last_part):
            return '_'.join(parts[:-1])
    return unique_id  # Return original if no suffix pattern found


# Helper function to create the agent graph
def create_graph(graph_nodes: list, graph_edges: list) -> StateGraph:
    """Create the workflow based on the React Flow graph structure."""
    graph = StateGraph(AgentState)
    graph.add_node("start_node", start)

    # Get analyst nodes from the configuration
    analyst_nodes = {key: (f"{key}_agent", config["agent_func"]) for key, config in ANALYST_CONFIG.items()}
    
    # Extract agent IDs from graph structure
    agent_ids = [node.id for node in graph_nodes]
    agent_ids_set = set(agent_ids)
    
    # Track which nodes are portfolio managers for special handling
    portfolio_manager_nodes = set()
    
    # Add agent nodes
    for unique_agent_id in agent_ids:
        base_agent_key = extract_base_agent_key(unique_agent_id)
        
        # Track portfolio manager nodes for special handling (before ANALYST_CONFIG check)
        if base_agent_key == "portfolio_manager":
            portfolio_manager_nodes.add(unique_agent_id)
            continue
            
        # Skip if the base agent key is not in our analyst configuration
        if base_agent_key not in ANALYST_CONFIG:
            continue
            
        node_name, node_func = analyst_nodes[base_agent_key]
        agent_function = create_agent_function(node_func, unique_agent_id)
        graph.add_node(unique_agent_id, agent_function)
    
    # Add portfolio manager nodes and their corresponding risk managers
    risk_manager_nodes = {}  # Map portfolio manager ID to risk manager ID
    for portfolio_manager_id in portfolio_manager_nodes:
        portfolio_manager_function = create_agent_function(portfolio_management_agent, portfolio_manager_id)
        graph.add_node(portfolio_manager_id, portfolio_manager_function)
        
        # Create unique risk manager for this portfolio manager
        suffix = portfolio_manager_id.split('_')[-1]
        risk_manager_id = f"risk_management_agent_{suffix}"
        risk_manager_nodes[portfolio_manager_id] = risk_manager_id
        
        # Add the risk manager node
        risk_manager_function = create_agent_function(risk_management_agent, risk_manager_id)
        graph.add_node(risk_manager_id, risk_manager_function)

    # Build connections based on React Flow graph structure
    nodes_with_incoming_edges = set()
    nodes_with_outgoing_edges = set()
    direct_to_portfolio_managers = {}  # Map analyst ID to portfolio manager ID for direct connections
    
    for edge in graph_edges:
        # Only consider edges between agent nodes (not from stock tickers)
        if edge.source in agent_ids_set and edge.target in agent_ids_set:
            source_base_key = extract_base_agent_key(edge.source)
            target_base_key = extract_base_agent_key(edge.target)
            
            nodes_with_incoming_edges.add(edge.target)
            nodes_with_outgoing_edges.add(edge.source)
            
            # Check if this is a direct connection from analyst to portfolio manager
            if (source_base_key in ANALYST_CONFIG and 
                source_base_key != "portfolio_manager" and 
                target_base_key == "portfolio_manager"):
                # Don't add direct edge to portfolio manager - we'll route through risk manager
                direct_to_portfolio_managers[edge.source] = edge.target
            else:
                # Add edge between agent nodes (but not direct to portfolio managers)
                graph.add_edge(edge.source, edge.target)
    
    # Connect start_node to nodes that don't have incoming edges from other agents
    for agent_id in agent_ids:
        if agent_id not in nodes_with_incoming_edges:
            base_agent_key = extract_base_agent_key(agent_id)
            if base_agent_key in ANALYST_CONFIG and base_agent_key != "portfolio_manager":
                graph.add_edge("start_node", agent_id)
    
    # ── Adversarial agent: auto-inject before each risk manager ───────────
    # All analysts that would normally connect directly to a risk manager are
    # re-routed through the adversarial agent first.
    adversarial_nodes: dict[str, str] = {}   # portfolio_manager_id → adversarial_node_id
    for portfolio_manager_id, risk_manager_id in risk_manager_nodes.items():
        suffix = portfolio_manager_id.split("_")[-1]
        adv_node_id = f"adversarial_agent_{suffix}"
        adv_function = create_agent_function(adversarial_agent, adv_node_id)
        graph.add_node(adv_node_id, adv_function)
        adversarial_nodes[portfolio_manager_id] = adv_node_id

    # Connect direct-to-portfolio-manager analysts to the adversarial node
    for analyst_id, portfolio_manager_id in direct_to_portfolio_managers.items():
        adv_node_id = adversarial_nodes[portfolio_manager_id]
        graph.add_edge(analyst_id, adv_node_id)

    # Connect each adversarial node to the risk manager
    for portfolio_manager_id, adv_node_id in adversarial_nodes.items():
        risk_manager_id = risk_manager_nodes[portfolio_manager_id]
        graph.add_edge(adv_node_id, risk_manager_id)

    # Connect each risk manager to its corresponding portfolio manager
    for portfolio_manager_id, risk_manager_id in risk_manager_nodes.items():
        graph.add_edge(risk_manager_id, portfolio_manager_id)
    
    # Connect portfolio managers to END
    for portfolio_manager_id in portfolio_manager_nodes:
        graph.add_edge(portfolio_manager_id, END)

    # Set the entry point to the start node
    graph.set_entry_point("start_node")
    return graph


async def run_graph_async(graph, portfolio, tickers, start_date, end_date, model_name, model_provider, request=None, db=None):
    """Async wrapper for run_graph to work with asyncio."""
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        None,
        lambda: run_graph(graph, portfolio, tickers, start_date, end_date, model_name, model_provider, request, db=db),
    )
    return result


def run_graph(
    graph: StateGraph,
    portfolio: dict,
    tickers: list[str],
    start_date: str,
    end_date: str,
    model_name: str,
    model_provider: str,
    request=None,
    db=None,
) -> dict:
    """
    Run the graph with the given portfolio, tickers, start date, end date,
    model name, and model provider.

    If `db` is provided, runs the learning pre-processing step first:
      - Regime detection (HMM)
      - Kelly + HRP sizing metadata
      - Memory context building
    All results are injected into `state["metadata"]`.
    """
    # ── Learning pre-processing step ──────────────────────────────────────
    regime_metadata: dict = {}
    sizing_metadata: dict = {}
    memory_contexts: dict = {}

    if db is not None:
        try:
            from app.backend.services.learning_service import LearningService
            from src.tools.api import get_prices, prices_to_df
            import pandas as pd

            svc = LearningService(db)

            # Fetch price data for regime detection
            prices_by_ticker: dict[str, pd.DataFrame] = {}
            returns_frames: dict[str, pd.Series] = {}
            for ticker in tickers:
                try:
                    prices = get_prices(ticker, start_date, end_date)
                    if prices:
                        df = prices_to_df(prices)
                        prices_by_ticker[ticker] = df
                        if len(df) > 1:
                            returns_frames[ticker] = df["close"].pct_change().dropna()
                except Exception as e:
                    logger.warning("Could not fetch prices for regime detection (%s): %s", ticker, e)

            # Regime detection
            if prices_by_ticker:
                regime_metadata = svc.run_regime_preprocessing(tickers, prices_by_ticker)

            # Kelly + HRP sizing
            returns_df = pd.DataFrame(returns_frames) if returns_frames else None
            sizing_metadata = svc.compute_sizing_metadata(tickers, regime_metadata, returns_df)

        except Exception as e:
            logger.warning("Learning pre-processing failed (non-fatal): %s", e)

    # Build initial state
    initial_state: dict = {
        "messages": [HumanMessage(content="Make trading decisions based on the provided data.")],
        "data": {
            "tickers": tickers,
            "portfolio": portfolio,
            "start_date": start_date,
            "end_date": end_date,
            "analyst_signals": {},
        },
        "metadata": {
            "show_reasoning": False,
            "model_name": model_name,
            "model_provider": model_provider,
            "request": request,
            "regimes": regime_metadata,
            "sizing": sizing_metadata,
            "memory_contexts": {},  # populated below
        },
    }

    # Memory context building (needs initial state with regimes)
    if db is not None:
        try:
            svc = LearningService(db)
            memory_contexts = svc.build_memory_contexts(tickers, initial_state)
            initial_state["metadata"]["memory_contexts"] = memory_contexts
        except Exception as e:
            logger.warning("Memory context build failed (non-fatal): %s", e)

    return graph.invoke(initial_state)


def parse_hedge_fund_response(response):
    """Parses a JSON string and returns a dictionary."""
    try:
        return json.loads(response)
    except json.JSONDecodeError as e:
        print(f"JSON decoding error: {e}\nResponse: {repr(response)}")
        return None
    except TypeError as e:
        print(f"Invalid response type (expected string, got {type(response).__name__}): {e}")
        return None
    except Exception as e:
        print(f"Unexpected error while parsing response: {e}\nResponse: {repr(response)}")
        return None

"""Helper functions for LLM"""

import json
from pydantic import BaseModel
from src.llm.models import get_model, get_model_info
from src.utils.progress import progress
from src.graph.state import AgentState

# ── Gap 6B: Regime → temperature mapping ──────────────────────────────────────
# Lower temperature in easy regimes (overconfidence risk);
# higher temperature in chaotic regimes (more exploration needed).
_REGIME_TEMPERATURE: dict[str, float] = {
    "bull_low":        0.3,   # Bull + LowVIX  — most overconfidence risk
    "bull_medium":     0.5,
    "bear_high":       0.7,
    "crisis":          0.9,   # Maximum uncertainty
    "chop":            0.6,
    "transition":      0.6,
    "bear_low":        0.4,
    "bear_medium":     0.6,
    "bull_high":       0.6,
    "default":         0.5,   # fallback
}

# Agents that use LLM calls and should have adaptive temperature applied
_LLM_AGENTS_WITH_TEMP = frozenset({
    "debate_chamber", "bull_agent", "bear_agent", "facilitator",
    "devil_advocate",
    "risk_seeking", "risk_neutral", "risk_conservative", "fund_manager",
    "reflective_agent", "memory_agent",
})


def _get_adaptive_temperature(regime: dict | None, agent_name: str | None) -> float | None:
    """Return adaptive temperature for the given regime and agent, or None if not applicable."""
    if not agent_name or agent_name not in _LLM_AGENTS_WITH_TEMP:
        return None
    if not regime:
        return None
    trend = (regime.get("trend") or "").lower()
    vix_level = (regime.get("volatility_regime") or "").lower()

    key = f"{trend}_{vix_level}"
    temp = _REGIME_TEMPERATURE.get(key)
    if temp is None:
        # Try broader fallbacks
        if vix_level == "crisis" or trend == "crisis":
            temp = _REGIME_TEMPERATURE["crisis"]
        elif trend in ("chop", "transition"):
            temp = _REGIME_TEMPERATURE[trend]
        else:
            temp = _REGIME_TEMPERATURE["default"]
    return temp


def _get_memory_context(agent_name: str | None, state: AgentState | None) -> str | None:
    """
    Retrieve per-domain memory context from state metadata.
    Returns None if no context is available.
    """
    if not agent_name or not state:
        return None
    memory_contexts = state.get("metadata", {}).get("memory_contexts", {})
    if not memory_contexts:
        return None

    from src.learning.memory_system import get_agent_domain
    domain = get_agent_domain(agent_name)
    return memory_contexts.get(domain) or memory_contexts.get("global")


def call_llm(
    prompt: any,
    pydantic_model: type[BaseModel],
    agent_name: str | None = None,
    state: AgentState | None = None,
    max_retries: int = 3,
    default_factory=None,
    regime: dict | None = None,   # Gap 6B: optional, read from state if not provided
) -> BaseModel:
    """
    Makes an LLM call with retry logic, handling both JSON supported and non-JSON supported models.

    Args:
        prompt: The prompt to send to the LLM
        pydantic_model: The Pydantic model class to structure the output
        agent_name: Optional name of the agent for progress updates and model config extraction
        state: Optional state object to extract agent-specific model configuration
        max_retries: Maximum number of retries (default: 3)
        default_factory: Optional factory function to create default response on failure

    Returns:
        An instance of the specified Pydantic model
    """
    
    # Extract model configuration if state is provided and agent_name is available
    if state and agent_name:
        model_name, model_provider = get_agent_model_config(state, agent_name)
    else:
        # Use system defaults when no state or agent_name is provided
        model_name = "gpt-4.1"
        model_provider = "OPENAI"

    # Extract API keys from state if available
    api_keys = None
    if state:
        request = state.get("metadata", {}).get("request")
        if request and hasattr(request, 'api_keys'):
            api_keys = request.api_keys

    model_info = get_model_info(model_name, model_provider)
    llm = get_model(model_name, model_provider, api_keys)

    # ── Gap 6B: Adaptive temperature ──────────────────────────────────────────
    if regime is None and state is not None:
        regime = state.get("global_regime") or state.get("metadata", {}).get("global_regime")
    adaptive_temp = _get_adaptive_temperature(regime, agent_name)
    if adaptive_temp is not None:
        try:
            llm = llm.bind(temperature=adaptive_temp)
        except Exception:
            pass  # Not all LLM wrappers support bind(); degrade gracefully

    # ── Memory context injection ───────────────────────────────────────────
    # If memory contexts are available in state, prepend them to the prompt.
    # Works for both string prompts and ChatPromptValue / BaseMessage objects.
    memory_ctx = _get_memory_context(agent_name, state)
    if memory_ctx:
        try:
            from langchain_core.messages import SystemMessage
            from langchain_core.prompt_values import ChatPromptValue

            if isinstance(prompt, ChatPromptValue):
                # Prepend a system message with the memory context
                existing_messages = list(prompt.messages)
                memory_msg = SystemMessage(content=f"[MEMORY CONTEXT]\n{memory_ctx}\n[END MEMORY CONTEXT]")
                # Insert after existing system messages (if any), before human messages
                insert_pos = 0
                for i, msg in enumerate(existing_messages):
                    if isinstance(msg, SystemMessage):
                        insert_pos = i + 1
                prompt = ChatPromptValue(messages=[*existing_messages[:insert_pos], memory_msg, *existing_messages[insert_pos:]])
            elif isinstance(prompt, str):
                prompt = f"[MEMORY CONTEXT]\n{memory_ctx}\n[END MEMORY CONTEXT]\n\n{prompt}"
        except Exception:
            pass   # Memory injection failure must never break LLM calls

    # For non-JSON support models, we can use structured output
    if not (model_info and not model_info.has_json_mode()):
        llm = llm.with_structured_output(
            pydantic_model,
            method="json_mode",
        )

    # Call the LLM with retries
    for attempt in range(max_retries):
        try:
            # Call the LLM
            result = llm.invoke(prompt)

            # For non-JSON support models, we need to extract and parse the JSON manually
            if model_info and not model_info.has_json_mode():
                parsed_result = extract_json_from_response(result.content)
                if parsed_result:
                    return pydantic_model(**parsed_result)
            else:
                return result

        except Exception as e:
            if agent_name:
                progress.update_status(agent_name, None, f"Error - retry {attempt + 1}/{max_retries}")

            if attempt == max_retries - 1:
                print(f"Error in LLM call after {max_retries} attempts: {e}")
                # Use default_factory if provided, otherwise create a basic default
                if default_factory:
                    return default_factory()
                return create_default_response(pydantic_model)

    # This should never be reached due to the retry logic above
    return create_default_response(pydantic_model)


def create_default_response(model_class: type[BaseModel]) -> BaseModel:
    """Creates a safe default response based on the model's fields."""
    default_values = {}
    for field_name, field in model_class.model_fields.items():
        if field.annotation == str:
            default_values[field_name] = "Error in analysis, using default"
        elif field.annotation == float:
            default_values[field_name] = 0.0
        elif field.annotation == int:
            default_values[field_name] = 0
        elif hasattr(field.annotation, "__origin__") and field.annotation.__origin__ == dict:
            default_values[field_name] = {}
        else:
            # For other types (like Literal), try to use the first allowed value
            if hasattr(field.annotation, "__args__"):
                default_values[field_name] = field.annotation.__args__[0]
            else:
                default_values[field_name] = None

    return model_class(**default_values)


def extract_json_from_response(content: str) -> dict | None:
    """Extracts JSON from markdown-formatted response."""
    try:
        json_start = content.find("```json")
        if json_start != -1:
            json_text = content[json_start + 7 :]  # Skip past ```json
            json_end = json_text.find("```")
            if json_end != -1:
                json_text = json_text[:json_end].strip()
                return json.loads(json_text)
    except Exception as e:
        print(f"Error extracting JSON from response: {e}")
    return None


def get_agent_model_config(state, agent_name):
    """
    Get model configuration for a specific agent from the state.
    Falls back to global model configuration if agent-specific config is not available.
    Always returns valid model_name and model_provider values.
    """
    request = state.get("metadata", {}).get("request")
    
    if request and hasattr(request, 'get_agent_model_config'):
        # Get agent-specific model configuration
        model_name, model_provider = request.get_agent_model_config(agent_name)
        # Ensure we have valid values
        if model_name and model_provider:
            return model_name, model_provider.value if hasattr(model_provider, 'value') else str(model_provider)
    
    # Fall back to global configuration (system defaults)
    model_name = state.get("metadata", {}).get("model_name") or "gpt-4.1"
    model_provider = state.get("metadata", {}).get("model_provider") or "OPENAI"
    
    # Convert enum to string if necessary
    if hasattr(model_provider, 'value'):
        model_provider = model_provider.value
    
    return model_name, model_provider

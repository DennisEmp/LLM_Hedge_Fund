from fastapi import APIRouter

from app.backend.routes.hedge_fund import router as hedge_fund_router
from app.backend.routes.health import router as health_router
from app.backend.routes.storage import router as storage_router
from app.backend.routes.flows import router as flows_router
from app.backend.routes.flow_runs import router as flow_runs_router
from app.backend.routes.ollama import router as ollama_router
from app.backend.routes.language_models import router as language_models_router
from app.backend.routes.api_keys import router as api_keys_router
from app.backend.routes.learning import router as learning_router
from app.backend.routes.apex import router as apex_router
from app.backend.routes.meta import router as meta_router, circuit_breaker_router
from app.backend.routes.alternative_data import router as alternative_data_router
from app.backend.routes.microstructure import router as microstructure_router
from app.backend.routes.portfolio import router as portfolio_router

# Main API router
api_router = APIRouter()

# Include sub-routers
api_router.include_router(health_router, tags=["health"])
api_router.include_router(hedge_fund_router, tags=["hedge-fund"])
api_router.include_router(storage_router, tags=["storage"])
api_router.include_router(flows_router, tags=["flows"])
api_router.include_router(flow_runs_router, tags=["flow-runs"])
api_router.include_router(ollama_router, tags=["ollama"])
api_router.include_router(language_models_router, tags=["language-models"])
api_router.include_router(api_keys_router, tags=["api-keys"])
api_router.include_router(learning_router, tags=["learning"])
api_router.include_router(apex_router, tags=["apex"])
api_router.include_router(meta_router, tags=["meta"])
api_router.include_router(circuit_breaker_router, tags=["apex"])
api_router.include_router(alternative_data_router, tags=["alternative-data"])   # Gap 4E
api_router.include_router(microstructure_router, tags=["microstructure"])       # Gap 5F
api_router.include_router(portfolio_router, tags=["portfolio"])                 # Gap 7D

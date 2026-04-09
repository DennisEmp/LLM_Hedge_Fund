import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from datetime import datetime, timedelta
import json, asyncio, threading, queue, traceback

app = FastAPI(title="AI Hedge Fund")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class AnalyzeRequest(BaseModel):
    ticker: str
    analysts: list[str]
    model_name: str = "llama3.1:8b"
    model_provider: str = "Ollama"

@app.get("/", response_class=HTMLResponse)
async def root():
    return (Path(__file__).parent / "hedge_fund_ui.html").read_text(encoding="utf-8")

@app.post("/api/analyze")
async def analyze(request: AnalyzeRequest):
    event_queue: queue.Queue = queue.Queue()
    def run_analysis():
        try:
            from src.utils import progress as progress_module
            original_update = progress_module.progress.update_status
            def patched_update(agent_id, ticker, status, analysis=None):
                original_update(agent_id, ticker, status, analysis)
                event_queue.put({"type":"progress","agent":agent_id,"ticker":ticker,"status":status,"analysis":analysis})
            progress_module.progress.update_status = patched_update
            from src.main import run_hedge_fund
            end_date   = datetime.now().strftime("%Y-%m-%d")
            start_date = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")
            portfolio  = {"cash": 100000.0, "positions": {}}
            result = run_hedge_fund(
                tickers=[request.ticker.upper()],
                start_date=start_date, end_date=end_date,
                portfolio=portfolio,
                model_name=request.model_name,
                model_provider=request.model_provider,
                selected_analysts=request.analysts,
                show_reasoning=True,
            )
            progress_module.progress.update_status = original_update
            decisions       = result.get("decisions", {}) if result else {}
            analyst_signals = result.get("analyst_signals", {}) if result else {}
            event_queue.put({"type":"result","decisions":decisions,"analyst_signals":analyst_signals})
        except Exception as e:
            event_queue.put({"type":"error","message":str(e),"traceback":traceback.format_exc()})
        finally:
            event_queue.put({"type":"done"})
    threading.Thread(target=run_analysis, daemon=True).start()
    async def generate():
        while True:
            try:
                event = await asyncio.get_event_loop().run_in_executor(None, lambda: event_queue.get(timeout=180))
                yield f"data: {json.dumps(event, default=str)}\n\n"
                if event["type"] in ("done","error"): break
            except Exception:
                yield "data: {\"type\":\"timeout\"}\n\n"
                break
    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)

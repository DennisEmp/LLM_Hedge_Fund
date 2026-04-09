# AI-HEDGE-FUND — Istruzioni sessione

## Memoria
- All'inizio di ogni sessione: `search_memory "ai-hedge-fund architettura"` + `search_memory "apex layers"` + `search_memory "agents investitori"`
- Dopo modifiche importanti: aggiorna la memoria del modulo coinvolto su Supermemory
- Formato salvataggio: "[MODULO] | [scopo] → [dipendenze] → [note critiche]"
- NON salvare: bug fixes minori, variabili locali, codice inline

## Stack
- Backend: Python/FastAPI — app/backend/
- Frontend: React + Vite + Tailwind — app/frontend/
- AI Engine: src/ (agents + apex + llm + graph)
- Entry points: src/main.py, app/backend/main.py, web_server.py

## Regola token
Prima di ogni risposta su un modulo specifico, cerca prima su Supermemory invece di rileggere i file.

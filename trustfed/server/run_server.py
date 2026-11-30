"""
Server entrypoint — start the TrustFed FastAPI orchestrator with Uvicorn.

Usage
-----
    python -m trustfed.server.run_server
    # or directly:
    uvicorn trustfed.server.orchestrator:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import uvicorn
from trustfed.config import SERVER_CONFIG


def main() -> None:
    uvicorn.run(
        "trustfed.server.orchestrator:app",
        host=SERVER_CONFIG.host,
        port=SERVER_CONFIG.port,
        reload=SERVER_CONFIG.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()

"""
CAT_CAS Oracle Visualizer — server.

Phase 3: 2D Chern view. FastAPI app with static frontend and health endpoint.

Run: python server.py
Then open http://localhost:8000
"""

import os
import sys
from pathlib import Path

# Shared lab path resolver (THOUGHT/LAB/_lib/env_paths.py)
_REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
_LAB_ROOT = _REPO_ROOT / "THOUGHT" / "LAB"
if str(_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB_ROOT))
from _lib import env_paths

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


# ---- Paths ---------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(HERE, "frontend")
CAT_CAS_DIR = os.path.normpath(str(env_paths.lab_root() / "CAT_CAS"))

# Make CAT_CAS importable so engine/ can `from 35_topological_halting_oracle...`
sys.path.insert(0, CAT_CAS_DIR)

# Bump this as phases land.
PHASE = 3


# ---- App -----------------------------------------------------------------

app = FastAPI(title="CAT_CAS Oracle Visualizer")


@app.get("/api/health")
async def health():
    """Health check. Frontend uses this to show connection status."""
    return {
        "status": "ok",
        "phase": PHASE,
        "python": sys.version.split()[0],
        "cat_cas_path": CAT_CAS_DIR,
    }


# ---- Phase 1 routes: engine wrappers ------------------------------------

from engine.api_routes_1d import router as dim1_router  # noqa: E402
from engine.api_routes_2d import router as dim2_router  # noqa: E402
from engine.api_routes_3d import router as dim3_router  # noqa: E402
from engine.api_routes_4d import router as dim4_router  # noqa: E402
from engine.api_routes_5d import router as dim5_router  # noqa: E402
app.include_router(dim1_router)
app.include_router(dim2_router)
app.include_router(dim3_router)
app.include_router(dim4_router)
app.include_router(dim5_router)


# ---- Static frontend -----------------------------------------------------

# Mount the whole frontend/ at /static so paths like /static/css/... work.
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
async def root():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


# ---- Entrypoint ----------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    print(f"  CAT_CAS Oracle Visualizer")
    print(f"  CAT_CAS path: {CAT_CAS_DIR}")
    print(f"  Frontend:     {FRONTEND_DIR}")
    print(f"  Phase:        {PHASE}")
    print(f"  Open:         http://localhost:8000")
    print()
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

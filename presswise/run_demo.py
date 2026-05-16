#!/usr/bin/env python3
"""
PRESSWISE Demo Launcher
========================
One-command demo that starts the full PRESSWISE stack:
  1. Backend (FastAPI + WebSocket stream)
  2. Frontend dev server (React dashboard)
  3. Live synthetic patient data simulation

Usage:
    python run_demo.py [--no-frontend] [--port 8000] [--open-browser]

Requirements:
    - Python 3.10+ with backend dependencies
    - Node.js 18+ (for frontend, skip with --no-frontend)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import platform
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).parent
BACKEND_DIR = ROOT_DIR / "backend"
FRONTEND_DIR = ROOT_DIR / "frontend"

# ANSI colours
CYAN   = "\033[96m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
BOLD   = "\033[1m"
RESET  = "\033[0m"
DIM    = "\033[2m"


def banner() -> None:
    print(f"""
{CYAN}{BOLD}
██████╗ ██████╗ ███████╗███████╗███████╗██╗    ██╗██╗███████╗███████╗
██╔══██╗██╔══██╗██╔════╝██╔════╝██╔════╝██║    ██║██║██╔════╝██╔════╝
██████╔╝██████╔╝█████╗  ███████╗███████╗██║ █╗ ██║██║███████╗█████╗  
██╔═══╝ ██╔══██╗██╔══╝  ╚════██║╚════██║██║███╗██║██║╚════██║██╔══╝  
██║     ██║  ██║███████╗███████║███████║╚███╔███╔╝██║███████║███████╗
╚═╝     ╚═╝  ╚═╝╚══════╝╚══════╝╚══════╝ ╚══╝╚══╝ ╚═╝╚══════╝╚══════╝
{RESET}
{DIM}Smart Textile Pressure Injury Prevention Platform{RESET}
{DIM}Research Prototype · Not a Medical Device{RESET}
""")


def check_python_deps() -> bool:
    """Verify key backend dependencies are installed."""
    required = ["fastapi", "uvicorn", "numpy", "scipy"]
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"{RED}Missing Python packages: {', '.join(missing)}{RESET}")
        print(f"{YELLOW}Run: pip install -r backend/requirements.txt{RESET}")
        return False
    return True


def check_node_deps() -> bool:
    """Verify frontend node_modules exist."""
    node_modules = FRONTEND_DIR / "node_modules"
    if not node_modules.exists():
        print(f"{YELLOW}Frontend dependencies not installed.{RESET}")
        print(f"{YELLOW}Run: cd frontend && npm install{RESET}")
        return False
    return True


def wait_for_backend(host: str = "localhost", port: int = 8000, timeout: float = 30.0) -> bool:
    """Poll backend health endpoint until it responds."""
    import urllib.request
    import urllib.error
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def start_backend(port: int = 8000) -> subprocess.Popen:
    """Launch uvicorn backend process."""
    env = os.environ.copy()
    env.update({
        "DEMO_MODE": "true",
        "USE_MOCK_INFERENCE": "true",
        "DEBUG": "false",
        "PORT": str(port),
        "DEMO_POSTURE_TRANSITION_INTERVAL_S": "30",  # faster transitions in demo
        "CORS_ORIGINS": '["http://localhost:5173","http://localhost:3000"]',
    })
    cmd = [
        sys.executable, "-m", "uvicorn",
        "main:app",
        "--host", "0.0.0.0",
        "--port", str(port),
        "--log-level", "warning",
    ]
    return subprocess.Popen(
        cmd,
        cwd=str(BACKEND_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def start_frontend(backend_port: int = 8000) -> subprocess.Popen:
    """Launch Vite dev server for the dashboard."""
    env = os.environ.copy()
    env["VITE_API_BASE_URL"] = f"http://localhost:{backend_port}"
    return subprocess.Popen(
        ["npm", "run", "dev"],
        cwd=str(FRONTEND_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="PRESSWISE Demo Launcher")
    parser.add_argument("--port", type=int, default=8000, help="Backend port")
    parser.add_argument("--no-frontend", action="store_true", help="Skip frontend")
    parser.add_argument("--open-browser", action="store_true", help="Auto-open browser")
    args = parser.parse_args()

    banner()

    # Dependency checks
    print(f"{BOLD}Checking dependencies...{RESET}")
    if not check_python_deps():
        sys.exit(1)

    if not args.no_frontend:
        frontend_ok = check_node_deps()
    else:
        frontend_ok = False

    processes: list[subprocess.Popen] = []

    def shutdown(sig=None, frame=None) -> None:
        print(f"\n{YELLOW}Shutting down PRESSWISE demo...{RESET}")
        for p in processes:
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                p.kill()
        print(f"{GREEN}Goodbye.{RESET}")
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ── Start backend ──
    print(f"\n{BOLD}Starting backend...{RESET}")
    backend = start_backend(port=args.port)
    processes.append(backend)

    print(f"  {DIM}Waiting for backend to be ready...{RESET}", end="", flush=True)
    if wait_for_backend(port=args.port, timeout=30):
        print(f" {GREEN}✓{RESET}")
    else:
        print(f" {RED}✗ (timeout){RESET}")
        print(f"{RED}Backend failed to start. Check backend/requirements.txt.{RESET}")
        shutdown()

    backend_url = f"http://localhost:{args.port}"
    api_docs_url = f"{backend_url}/docs"
    print(f"  {GREEN}→ API:       {backend_url}{RESET}")
    print(f"  {GREEN}→ API Docs:  {api_docs_url}{RESET}")

    # ── Start frontend ──
    frontend_url = None
    if not args.no_frontend and frontend_ok:
        print(f"\n{BOLD}Starting dashboard...{RESET}")
        frontend = start_frontend(backend_port=args.port)
        processes.append(frontend)
        frontend_url = "http://localhost:5173"
        time.sleep(3)  # Give Vite time to start
        print(f"  {GREEN}→ Dashboard: {frontend_url}{RESET}")
    elif args.no_frontend:
        print(f"\n{YELLOW}Frontend skipped (--no-frontend){RESET}")
    else:
        print(f"\n{YELLOW}Frontend skipped (npm install required){RESET}")

    # ── Summary ──
    print(f"""
{CYAN}{BOLD}═══════════════════════════════════════════{RESET}
{BOLD}  PRESSWISE DEMO IS RUNNING{RESET}
{CYAN}{BOLD}═══════════════════════════════════════════{RESET}

  {GREEN}API Server:  {backend_url}{RESET}
  {GREEN}API Docs:    {api_docs_url}{RESET}
{f"  {GREEN}Dashboard:   {frontend_url}{RESET}" if frontend_url else ""}

  {DIM}4 synthetic patients being monitored{RESET}
  {DIM}Real-time pressure maps at 2 Hz{RESET}
  {DIM}AI risk scoring (mock inference){RESET}
  {DIM}Posture transitions every 30 seconds{RESET}

  {YELLOW}Press Ctrl+C to stop{RESET}
{CYAN}{BOLD}═══════════════════════════════════════════{RESET}
""")

    if args.open_browser and frontend_url:
        time.sleep(2)
        webbrowser.open(frontend_url)
    elif args.open_browser:
        webbrowser.open(api_docs_url)

    # ── Keep alive ──
    try:
        while True:
            # Check if backend is still alive
            if backend.poll() is not None:
                print(f"{RED}Backend process exited unexpectedly.{RESET}")
                shutdown()
            time.sleep(2)
    except KeyboardInterrupt:
        shutdown()


if __name__ == "__main__":
    main()

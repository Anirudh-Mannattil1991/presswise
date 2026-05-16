#!/usr/bin/env bash
# PRESSWISE Setup Script
# ======================
# Installs all dependencies for backend, frontend, and ML pipeline.
# Usage: ./scripts/setup.sh [--dev] [--ml-only] [--backend-only] [--frontend-only]

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ANSI colours
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

log_info()    { echo -e "${CYAN}[INFO]${NC} $*"; }
log_success() { echo -e "${GREEN}[OK]${NC}   $*"; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error()   { echo -e "${RED}[ERR]${NC}  $*"; }

INSTALL_BACKEND=true
INSTALL_FRONTEND=true
INSTALL_ML=true
DEV_MODE=false

for arg in "$@"; do
  case $arg in
    --dev)            DEV_MODE=true ;;
    --backend-only)   INSTALL_FRONTEND=false; INSTALL_ML=false ;;
    --frontend-only)  INSTALL_BACKEND=false;  INSTALL_ML=false ;;
    --ml-only)        INSTALL_BACKEND=false;  INSTALL_FRONTEND=false ;;
  esac
done

echo ""
echo -e "${BOLD}${CYAN}PRESSWISE Setup${NC}"
echo "================================"
echo ""

# ── Python check ────────────────────────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
  log_error "Python 3 not found. Install Python 3.10+ first."
  exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)

if [[ $PYTHON_MAJOR -lt 3 || ($PYTHON_MAJOR -eq 3 && $PYTHON_MINOR -lt 10) ]]; then
  log_error "Python 3.10+ required. Found: $PYTHON_VERSION"
  exit 1
fi
log_success "Python $PYTHON_VERSION"

# ── Backend ──────────────────────────────────────────────────────────────────
if $INSTALL_BACKEND; then
  log_info "Installing backend dependencies..."
  cd "$ROOT_DIR/backend"

  # Create virtual environment if it doesn't exist
  if [[ ! -d ".venv" ]]; then
    python3 -m venv .venv
    log_success "Created virtual environment: backend/.venv"
  fi

  source .venv/bin/activate
  pip install --upgrade pip --quiet
  pip install -r requirements.txt --quiet
  
  if $DEV_MODE; then
    pip install pytest pytest-asyncio httpx ruff black mypy --quiet
  fi

  # Copy .env if not exists
  if [[ ! -f ".env" ]] && [[ -f ".env.example" ]]; then
    cp .env.example .env
    log_success "Created backend/.env from .env.example"
  fi

  deactivate
  log_success "Backend dependencies installed"
fi

# ── ML Pipeline ──────────────────────────────────────────────────────────────
if $INSTALL_ML; then
  log_info "Installing ML dependencies..."
  cd "$ROOT_DIR/backend"

  if [[ -d ".venv" ]]; then
    source .venv/bin/activate
  fi

  # Install PyTorch (CPU version for compatibility)
  if ! python3 -c "import torch" 2>/dev/null; then
    log_info "Installing PyTorch (CPU)..."
    pip install torch==2.1.1 --index-url https://download.pytorch.org/whl/cpu --quiet
  else
    log_success "PyTorch already installed"
  fi

  pip install scikit-learn onnxruntime --quiet

  if [[ -d ".venv" ]]; then
    deactivate
  fi
  log_success "ML dependencies installed"
fi

# ── Frontend ─────────────────────────────────────────────────────────────────
if $INSTALL_FRONTEND; then
  if ! command -v node &>/dev/null; then
    log_warn "Node.js not found — skipping frontend setup"
    log_warn "Install Node.js 18+ to use the dashboard"
  else
    NODE_VERSION=$(node --version)
    log_success "Node.js $NODE_VERSION"
    log_info "Installing frontend dependencies..."
    cd "$ROOT_DIR/frontend"
    npm install --silent
    log_success "Frontend dependencies installed"
  fi
fi

# ── Create directories ────────────────────────────────────────────────────────
log_info "Creating data directories..."
mkdir -p "$ROOT_DIR/datasets/synthetic/train"
mkdir -p "$ROOT_DIR/datasets/synthetic/val"
mkdir -p "$ROOT_DIR/datasets/synthetic/test"
mkdir -p "$ROOT_DIR/checkpoints/reconstruction"
mkdir -p "$ROOT_DIR/checkpoints/risk"
mkdir -p "$ROOT_DIR/edge/models"
mkdir -p "$ROOT_DIR/evaluation_results"
log_success "Directories created"

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}${GREEN}Setup complete!${NC}"
echo ""
echo "Quick start:"
echo ""
echo -e "  ${CYAN}# Start demo (backend + frontend):${NC}"
echo -e "  python run_demo.py --open-browser"
echo ""
echo -e "  ${CYAN}# Backend only:${NC}"
echo -e "  cd backend && source .venv/bin/activate && uvicorn main:app --reload"
echo ""
echo -e "  ${CYAN}# Frontend only:${NC}"
echo -e "  cd frontend && npm run dev"
echo ""
echo -e "  ${CYAN}# Generate synthetic dataset:${NC}"
echo -e "  cd ml && python data/synthetic_generator.py"
echo ""
echo -e "  ${CYAN}# Run tests:${NC}"
echo -e "  pytest tests/"
echo ""

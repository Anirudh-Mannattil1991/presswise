# Contributing to PRESSWISE

Thank you for your interest in contributing to PRESSWISE!

## Development Setup

```bash
git clone https://github.com/presswise/presswise.git
cd presswise
./scripts/setup.sh --dev
```

## Code Style

- **Python**: `ruff` for linting, `black` for formatting (line length 100)
- **TypeScript**: ESLint + strict TypeScript
- **Commits**: Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`)

## Running Tests

```bash
# All tests
pytest tests/ -v

# Backend unit tests only
pytest tests/unit/ -v

# API tests (requires running backend)
pytest tests/api/ -v

# ML model tests
pytest tests/unit/test_models.py -v
```

## Pre-commit Hooks

```bash
pip install pre-commit
pre-commit install
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch: `git checkout -b feat/your-feature`
3. Write tests for new functionality
4. Ensure all tests pass: `pytest tests/`
5. Format code: `black backend/` and `ruff check backend/`
6. Submit PR with clear description

## Research Prototype Notice

PRESSWISE is a research prototype. Contributions must maintain the prototype nature
and must not make claims of clinical effectiveness or regulatory compliance.
All contributions must include appropriate research disclaimers.

## Areas for Contribution

- 📊 **ML**: Improved reconstruction architectures, better risk models
- 🎨 **Frontend**: Dashboard improvements, new visualisations
- 🔧 **Backend**: Additional alert types, patient data models
- 📝 **Docs**: Clinical background, algorithm documentation
- 🧪 **Tests**: Improved test coverage

## License

By contributing, you agree your contributions will be licensed under the MIT License.

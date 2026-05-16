"""
PRESSWISE Test Configuration
"""
import sys
from pathlib import Path

# Make backend and ml importable from tests
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))
sys.path.insert(0, str(Path(__file__).parent.parent / "ml"))

import pytest


@pytest.fixture(scope="session")
def event_loop_policy():
    """Use default event loop policy for async tests."""
    import asyncio
    return asyncio.DefaultEventLoopPolicy()

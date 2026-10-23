"""Conftest for BiasFormer Person 4 tests."""
import sys
from pathlib import Path

# Always add project root and scripts dir to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

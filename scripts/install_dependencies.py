#!/usr/bin/env python3
"""Install V9.1 dependencies without invoking legacy ``setup.py`` builds.

The script is safe for Kaggle/Jupyter and normal virtual environments.  It:
1. validates the supported Python range;
2. upgrades packaging tools;
3. installs required packages from binary wheels only;
4. installs FAISS only when a compatible wheel exists;
5. verifies important imports and prints actionable diagnostics.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import subprocess
import sys
from pathlib import Path

SUPPORTED_MIN = (3, 10)
SUPPORTED_MAX_EXCLUSIVE = (3, 13)
REQUIRED_IMPORTS = {
    "fastapi": "fastapi",
    "pydantic": "pydantic",
    "pydantic-settings": "pydantic_settings",
    "python-multipart": "multipart",
    "requests": "requests",
    "lxml": "lxml",
    "pypdf": "pypdf",
    "pandas": "pandas",
    "numpy": "numpy",
    "scikit-learn": "sklearn",
    "joblib": "joblib",
    "neo4j": "neo4j",
    "openai": "openai",
    "transformers": "transformers",
    "datasets": "datasets",
    "sentence-transformers": "sentence_transformers",
    "torch": "torch",
    "accelerate": "accelerate",
    "kagglehub": "kagglehub",
    "pyarrow": "pyarrow",
    "openpyxl": "openpyxl",
}


def run_pip(arguments: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run pip in the current kernel/interpreter rather than an unrelated executable."""

    command = [sys.executable, "-m", "pip", *arguments]
    print("\n$", " ".join(command), flush=True)
    environment = os.environ.copy()
    environment.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    environment.setdefault("PIP_PREFER_BINARY", "1")
    return subprocess.run(command, check=check, env=environment, text=True)


def validate_python() -> None:
    version = sys.version_info[:2]
    print(f"Python: {platform.python_version()} ({sys.executable})")
    print(f"Platform: {platform.platform()}")
    if not (SUPPORTED_MIN <= version < SUPPORTED_MAX_EXCLUSIVE):
        raise RuntimeError(
            "Environment Health AI Platform V9.1 supports Python 3.10-3.12. "
            f"Detected Python {platform.python_version()}. Create/select a Python 3.11 or 3.12 "
            "environment before installing; this avoids missing ML wheels and opaque metadata errors."
        )


def verify_imports() -> None:
    missing = [package for package, module in REQUIRED_IMPORTS.items() if importlib.util.find_spec(module) is None]
    if missing:
        raise RuntimeError(
            "Dependency installation finished but these modules are still missing: " + ", ".join(missing)
        )
    print("\nRequired dependency import check: OK")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--requirements",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "requirements.txt",
    )
    parser.add_argument(
        "--skip-faiss",
        action="store_true",
        help="Do not attempt optional FAISS installation; NumPy RAG fallback remains available.",
    )
    args = parser.parse_args()

    validate_python()
    requirements_path = args.requirements.expanduser().resolve()
    if not requirements_path.exists():
        raise FileNotFoundError(requirements_path)

    # Recent build tools improve wheel metadata handling. Required packages are then
    # constrained to wheels, so pip never falls back to ``python setup.py egg_info``.
    run_pip([
        "install",
        "--upgrade",
        "pip>=24.3,<27",
        "setuptools>=75,<82",
        "wheel>=0.44,<1",
        "packaging>=24,<27",
    ])
    run_pip([
        "install",
        "--only-binary=:all:",
        "--upgrade-strategy=only-if-needed",
        "-r",
        str(requirements_path),
    ])

    if not args.skip_faiss and importlib.util.find_spec("faiss") is None:
        print("\nTrying optional faiss-cpu wheel. Failure is non-fatal because NumPy fallback is enabled.")
        result = run_pip([
            "install",
            "--only-binary=:all:",
            "--upgrade-strategy=only-if-needed",
            "faiss-cpu>=1.9,<2",
        ], check=False)
        if result.returncode != 0:
            print("FAISS wheel is unavailable for this interpreter/platform; continuing with NumPy RAG fallback.")

    verify_imports()
    print("\nInstallation completed. In Jupyter/Kaggle, restart the kernel once before importing upgraded packages.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

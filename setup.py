#!/usr/bin/env python3
"""Cross-platform setup and launch entrypoint for Swaggifier.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_ID = "NemoChonk-Nano-95B-A7B"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8099
DEFAULT_CONFIG_PATH = ROOT / "swaggifier_config.json"
MODELS_JSON_PATH = ROOT / "docs" / "models" / "models.json"
CMAKE_MODELS_PATH = ROOT / "cmake" / "models.cmake"
REQUIREMENTS_PATH = ROOT / "requirements.txt"
REQUIREMENTS_TEST_PATH = ROOT / "requirements-test.txt"

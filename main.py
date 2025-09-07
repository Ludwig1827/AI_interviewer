#!/usr/bin/env python3
"""
AI Mock Interview Coach System
Entry point for the application
"""

import sys
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(override=True)

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.cli.interview_cli import main

if __name__ == "__main__":
    main()
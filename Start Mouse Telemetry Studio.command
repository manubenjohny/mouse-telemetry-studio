#!/bin/bash
# macOS / Linux, running from source: double-click (macOS) or run this file. Needs Python 3.10+.
cd "$(dirname "$0")"
python3 -c "import numpy, scipy, sklearn" 2>/dev/null || python3 -m pip install -r requirements.txt
python3 mts.py

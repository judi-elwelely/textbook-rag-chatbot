#!/usr/bin/env bash
# Installs the packages, checks the project, then starts the app.
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt
.venv/bin/python scripts/preflight.py
exec .venv/bin/python -m streamlit run app.py "$@"

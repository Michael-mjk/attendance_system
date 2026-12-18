#!/usr/bin/env bash
cd "$(dirname "$0")"
source .venv/bin/activate
streamlit run app.py --theme.base="dark" --server.headless=false
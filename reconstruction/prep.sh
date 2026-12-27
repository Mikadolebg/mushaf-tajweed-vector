#!/bin/sh
# Préparations longues : polices puis pages authentiques recalées
cd "$(dirname "$0")"
.venv/Scripts/python precalcul_polices.py 5 && .venv/Scripts/python precalcul.py 1 604 4

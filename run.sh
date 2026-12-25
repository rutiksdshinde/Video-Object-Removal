#!/bin/sh
cd "$(dirname "$0")"
[ -f venv/.ready ] || sh setup.sh || exit 1
exec venv/bin/python app/server.py

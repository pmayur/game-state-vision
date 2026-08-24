#!/usr/bin/env bash
set -euo pipefail

if [ $# -ne 1 ]; then
  echo "Usage: ./convert_notebook.sh path/to/notebook.ipynb"
  exit 1
fi

jupyter nbconvert --to script "$1"

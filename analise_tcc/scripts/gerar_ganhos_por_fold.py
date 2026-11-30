#!/usr/bin/env python3
"""Regenera a tabela de ganhos pareados por fold experimental do Apêndice A."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'parcelas'))
from apendices import gain_tables, load


if __name__ == '__main__':
    gain_tables(*load())

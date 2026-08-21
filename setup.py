"""Shim kept so `pip install -e .` keeps working.

All packaging metadata now lives in pyproject.toml; declaring name/packages in
both places makes setuptools error on the duplication.
"""

from setuptools import setup

setup()

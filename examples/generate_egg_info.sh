#!/usr/bin/env bash
set -e

# Generate local package metadata for SGLang plugin discovery.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python -c 'from setuptools import setup; setup()' -q egg_info

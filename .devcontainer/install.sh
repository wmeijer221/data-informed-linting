#!/bin/bash

pip install --upgrade pip
pip install poetry black pytest-xdist

poetry lock --no-update
poetry install

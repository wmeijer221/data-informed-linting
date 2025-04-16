#!/bin/bash

pip install --upgrade pip
pip install poetry black

poetry lock --no-update
poetry install

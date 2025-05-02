#!/bin/bash

pip install --upgrade pip
pip install -r .devcontainer/dev-requirements.txt

poetry lock
poetry install

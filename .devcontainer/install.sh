#!/bin/bash

pip install --upgrade pip
pip install poetry

poetry lock
poetry install

apt-get update
apt-get install graphviz

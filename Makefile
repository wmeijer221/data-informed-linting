build_run: build run

build:
	uv build
	uv pip install ./dist/dille-0.11.1.tar.gz

run:
	pylint --load-plugins=dille --enable=non-unique-returns ./dille/tests/resources/simple_svm.py

lint:
	# Runs black checker
	uv run --active black --check dille tests
	# Runs flake8 using the config file
	uv run --active flake8 dille tests --count --select=E9,F63,F7,F82 --show-source --statistics
	uv run --active flake8 dille tests --count --exit-zero --statistics

profile:
	uv run --active pytest tests --profile-svg

test:
	uv run --active pytest .

metrics:
	./scripts/project_complexity/update_complexity_metrics.sh

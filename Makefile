build_run: build run

build:
	poetry build
	pip install ./dist/dille-0.10.0.tar.gz

run:
	pylint --load-plugins=dille --enable=non-unique-returns ./dille/tests/resources/simple_svm.py

lint:
	# Runs black checker
	poetry run black --check dille tests
	# Runs flake8 using the config file
	poetry run flake8 dille tests --count --select=E9,F63,F7,F82 --show-source --statistics
	poetry run flake8 dille tests --count --exit-zero --statistics

profile:
	poetry run pytest tests --profile-svg

test:
	poetry run pytest .

metrics:
	./scripts/project_complexity/update_complexity_metrics.sh

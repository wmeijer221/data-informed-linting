build_run: build run

build:
	poetry build
	pip install ./dist/dille-0.9.0.tar.gz

run:
	pylint --load-plugins=dille --enable=non-unique-returns ./dille/tests/resources/simple_svm.py

lint:
	# Runs black checker
	black --check dille tests
	# stop the build if there are Python syntax errors or undefined names
	flake8 dille tests --count --select=E9,F63,F7,F82 --show-source --statistics
	# exit-zero treats all errors as warnings. The GitHub editor is 127 chars wide
	flake8 dille tests --count --exit-zero --max-complexity=15 --max-line-length=127 --statistics

profile:
	poetry run pytest tests --profile-svg

test:
	poetry run pytest .

metrics:
	./scripts/project_complexity/update_complexity_metrics.sh

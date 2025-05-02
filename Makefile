build_run: build run

build:
	poetry build
	pip install ./dist/dille-0.3.2.tar.gz

run:
	pylint --load-plugins=dille --enable=non-unique-returns ./dille/tests/resources/simple_svm.py

lint:
	# Runs black checker
	black --check .
	# stop the build if there are Python syntax errors or undefined names
	flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
	# exit-zero treats all errors as warnings. The GitHub editor is 127 chars wide
	flake8 . --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics

test:
	poetry run pytest .

metrics:
	python ./misc/project_complexity/update_complexity_metrics.py

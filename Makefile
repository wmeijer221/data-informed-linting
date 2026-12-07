build:
	uv build
	uv pip install --python .venv/bin/python ./dist/dille-0.14.3.tar.gz

test:
	uv run pytest .

profile:
	uv run pytest tests --profile-svg

metrics:
	chmod +x ./scripts/bumpver_pre_commit_hook.sh
	./scripts/bumpver_pre_commit_hook.sh

# Python files under dille/ and tests/ changed on this branch (relative to its merge-base
# with BASE_BRANCH), including uncommitted and untracked files. Deleted files are left out.
BASE_BRANCH ?= main
CHANGED_PY = $(shell { git diff --name-only --diff-filter=d $$(git merge-base HEAD $(BASE_BRANCH)) -- dille tests; \
	git ls-files --others --exclude-standard -- dille tests; } | grep '\.py$$' | sort -u)

clean:
ifeq ($(strip $(CHANGED_PY)),)
	@echo "No changed Python files to clean."
else
	uv run isort $(CHANGED_PY)
	uv run black $(CHANGED_PY)
endif

# Runs every check even if an earlier one fails, so you get the full overview;
# still exits non-zero if any check failed.
lint:
ifeq ($(strip $(CHANGED_PY)),)
	@echo "No changed Python files to lint."
else
	@status=0; \
	echo "== black =="; \
	uv run black --check $(CHANGED_PY) || status=1; \
	echo "== flake8 (errors) =="; \
	uv run flake8 $(CHANGED_PY) --count --select=E9,F63,F7,F82 --show-source --statistics || status=1; \
	echo "== flake8 (warnings) =="; \
	uv run flake8 $(CHANGED_PY) --count --exit-zero --statistics; \
	exit $$status
endif

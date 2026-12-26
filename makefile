.PHONY: install install-dev reset

install:
	uv sync --no-dev --extra train --extra ray

install-dev:
	uv sync
	uv run pre-commit install

# make main and dev the same as on github
reset:
	@test -z "$$(git status --porcelain)" || { echo "There are uncommitted changes, commit or stash them first."; exit 1; }
	git fetch --prune origin
	@echo "Commits that will be lost:"
	@for branch in main dev; do git --no-pager log --oneline "origin/$$branch..$$branch" || exit 1; done
	@printf "Reset main and dev to origin? [y/N] "; read answer; test "$$answer" = y
	git checkout main
	git reset --hard origin/main
	git checkout dev
	git reset --hard origin/dev
	$(MAKE) install

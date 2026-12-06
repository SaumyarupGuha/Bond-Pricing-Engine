# One-command entry points.  `make run` needs only Docker.
IMAGE ?= bondengine:1.0.0
TEST_IMAGE ?= bondengine-test:1.0.0
UID_GID := $(shell id -u 2>/dev/null || echo 1000):$(shell id -g 2>/dev/null || echo 1000)
# .git is not copied into the image, so pass the commit in for the audit trail
GIT_SHA := $(shell git rev-parse HEAD 2>/dev/null || echo unknown)

.PHONY: run build test docker-test local-run bench serve clean

## build the image and run the end-to-end demo; report lands in ./out/report.html
run: build
	mkdir -p out
	docker run --rm --user $(UID_GID) -e GIT_SHA=$(GIT_SHA) -v "$(CURDIR)/out:/app/out" $(IMAGE)

build:
	docker build -t $(IMAGE) .

## full test suite inside the pinned container
docker-test:
	docker build --target test -t $(TEST_IMAGE) .
	docker run --rm $(TEST_IMAGE)

## local development (requires uv)
test:
	uv run pytest

local-run:
	uv run bondengine demo

bench:
	uv run bondengine bench

serve: build
	docker run --rm -p 8000:8000 $(IMAGE) serve --host 0.0.0.0 --port 8000

clean:
	rm -rf out .pytest_cache .hypothesis

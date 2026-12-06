IMAGE_NAME ?= yubi-portfolio-manager
SEED ?= 42
OUTPUT_DIR ?= outputs

.PHONY: build run test clean

build:
	docker build -t $(IMAGE_NAME) .

run: build
	mkdir -p $(OUTPUT_DIR)
	docker run --rm -v "$(CURDIR)/$(OUTPUT_DIR):/app/outputs" $(IMAGE_NAME) python -m src.main --seed $(SEED) --output-dir /app/outputs

test:
	docker run --rm $(IMAGE_NAME) python -m pytest -v

clean:
	rm -rf $(OUTPUT_DIR) .pytest_cache


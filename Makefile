.PHONY: test lint web-build serve

test:
	python -m pytest -q

lint:
	ruff check src tests

web-build:
	cd web && npm run build

serve:
	python -m uvicorn forgeai.api.main:app --host 0.0.0.0 --port 7860

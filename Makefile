.PHONY: setup run setup-local run-local

# Docker workflow
setup:
	docker compose build
	docker compose --profile generate run --rm generate

run:
	docker compose up

# Local workflow
setup-local:
	pip install -r requirements.txt
	python generate_examples.py

run-local:
	streamlit run dashboard/app.py

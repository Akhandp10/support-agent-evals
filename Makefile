PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: setup data golden eval reproduce test demo clean

setup:
	python3 -m venv .venv
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -e ".[dev]"

data:
	$(PY) -m support_agent.data.download
	$(PY) -m support_agent.data.build_pairs

golden:
	$(PY) -m support_agent.data.sample_golden

eval:
	$(PY) -m support_agent.eval.run --out results

reproduce:
	LLM_OFFLINE=1 $(PY) -m support_agent.eval.run --out results

test:
	$(PY) -m pytest -q

demo:
	LLM_OFFLINE=0 $(PY) -m support_agent.cli demo "$(MSG)"

clean:
	rm -rf results/*.tmp .pytest_cache

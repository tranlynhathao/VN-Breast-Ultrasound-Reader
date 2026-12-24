# Paths on one machine go into local.mk, which is not committed.
-include local.mk
DATA ?= data
PY ?= python
export PYTHONPATH := $(DATA)/pkgs:src:.
export AUDIT := $(DATA)/audit
export PYTHONDONTWRITEBYTECODE := 1

test:
	$(PY) -m pytest -q -p no:cacheprovider tests
	node --test tests/test_web.mjs

release-check:
	$(PY) scripts/check_release.py

serve:
	node scripts/serve.mjs 8811

PYTHON ?= python

.PHONY: verify-m1 verify-m2 verify-m3 verify-m4 verify-m5 verify-all
verify-m1 verify-m2 verify-m3 verify-m4 verify-m5 verify-all:
	$(PYTHON) scripts/verify.py $(patsubst verify-%,%,$@)

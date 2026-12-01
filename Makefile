PYTHON ?= python
FD001 = data/raw/train_FD001.txt
export OMP_NUM_THREADS ?= 1
export OPENBLAS_NUM_THREADS ?= 1
.PHONY: fetch classical deep ai4i report replay verify test reproduce evaluate-official
.NOTPARALLEL:

fetch:
	$(PYTHON) -m driftsense.data fetch --out data/raw

classical:
	$(PYTHON) -m driftsense.train --data $(FD001) --require-full

deep:
	$(PYTHON) -m driftsense.deep --data $(FD001)

ai4i:
	$(PYTHON) -m driftsense.ai4i

evaluate-official:
	$(PYTHON) -m driftsense.evaluate_official

report:
	$(PYTHON) -m driftsense.report

replay:
	$(PYTHON) -m driftsense.prepare_replay

verify:
	$(PYTHON) -m driftsense.manifest

test:
	$(PYTHON) -m pytest

reproduce: fetch classical deep ai4i evaluate-official report replay
	$(PYTHON) -m driftsense.manifest --write

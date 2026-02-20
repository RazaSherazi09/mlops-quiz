PYTHON=python

preprocess:
	$(PYTHON) src/preprocess.py

train: preprocess
	$(PYTHON) src/train.py

evaluate: train
	$(PYTHON) src/evaluate.py

all: preprocess train evaluate

clean:
	del /Q data\processed\*.csv 2>nul
	del /Q models\*.pkl 2>nul
	del /Q results\*.txt 2>nul
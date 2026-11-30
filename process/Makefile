# 
# Authors: SCB
# Maintainers: SCB
# Copyright: 2026, VIRTUALSOFT
# =========================================
# /bets_pru/process/

HERE := $(shell git rev-parse --show-toplevel)
PYTHON := $(HERE)/.venv/bin/python


.PHONY: all clean

all: \
	output/results_1.xlsx \
	output/results_2.xlsx

clean:
	-rm output/*

output/results_1.xlsx output/results_2.xlsx &: \
		src/bets_test.py \
		$(HERE)/data_orgn/Prueba_Modelamiento/datos/abuso_bonos.csv \
		$(HERE)/data_orgn/Prueba_Modelamiento/datos/usuarios.csv \
		$(HERE)/data_orgn/Prueba_Modelamiento/datos/embeddings.csv
	-mkdir output
	$(PYTHON) src/bets_test.py \
			--input_bonos=$(HERE)/data_orgn/Prueba_Modelamiento/datos/abuso_bonos.csv \
			--input_usuarios=$(HERE)/data_orgn/Prueba_Modelamiento/datos/usuarios.csv \
			--input_embeddings=$(HERE)/data_orgn/Prueba_Modelamiento/datos/embeddings.csv \
			--output_result_1=$(HERE)/process/output/results_1.xlsx \
			--output_result_2=$(HERE)/process/output/results_2.xlsx

# done.

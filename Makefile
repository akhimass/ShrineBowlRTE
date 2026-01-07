.PHONY: install scan idmap traits model_wr model_cb engine all clean help

PYTHON := python3.10
PIP := $(PYTHON) -m pip

help:
	@echo "PRTM Engine Makefile"
	@echo ""
	@echo "Available targets:"
	@echo "  make install    - Install Python dependencies"
	@echo "  make scan       - Run parquet schema scan"
	@echo "  make idmap      - Build identity mapping (tracking <-> registry <-> college)"
	@echo "  make traits     - Compute tracking-to-trait features"
	@echo "  make model_wr   - Train WR role prediction model"
	@echo "  make model_cb   - Train CB role prediction model"
	@echo "  make engine     - Run forecasting + drill-value engine (WR & CB)"
	@echo "  make all        - Run full pipeline: scan -> idmap -> traits -> model_wr -> model_cb"
	@echo "  make clean      - Remove generated outputs and cache"
	@echo "  make help       - Show this help message"

install:
	@echo "Installing dependencies..."
	$(PIP) install -r requirements.txt
	@echo "✅ Dependencies installed"

scan:
	@echo "Running parquet schema scan..."
	$(PYTHON) parquet_schema_scan.py
	@echo "✅ Schema scan complete"

idmap:
	@echo "Building identity mapping..."
	$(PYTHON) src/idmap.py
	@echo "✅ Identity mapping complete"

traits:
	@echo "Computing tracking-to-trait features..."
	$(PYTHON) -m src.pipeline.build_traits
	@echo "✅ Trait engineering complete"

model_wr:
	@echo "Training WR role prediction model..."
	$(PYTHON) src/model_wr.py
	@echo "✅ WR model training complete"

model_cb:
	@echo "Training CB role prediction model..."
	$(PYTHON) src/model_cb.py
	@echo "✅ CB model training complete"

engine:
	@echo "Running forecasting + drill-value engine..."
	$(PYTHON) -m src.pipeline.run_engine
	@echo "✅ Engine complete"

eval:
	@echo "Running engine effectiveness evaluation..."
	$(PYTHON) -m src.eval.engine_effectiveness
	@echo "✅ Evaluation complete"

all: scan idmap traits model_wr model_cb
	@echo "✅ Full pipeline complete"

clean:
	@echo "Cleaning generated files..."
	rm -rf __pycache__ src/__pycache__ outputs/tables/*.csv outputs/figures/*.png outputs/figures/*.pdf
	rm -rf data/processed/*.parquet data/processed/*.csv
	@echo "✅ Clean complete"


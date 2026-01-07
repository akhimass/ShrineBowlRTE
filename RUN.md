# Running the PRTM Engine

## Prerequisites

This project uses Python 3.10 via pyenv. The `.python-version` file is configured.

## Setup

1. **Install dependencies:**
   ```bash
   python3.10 -m pip install -r requirements.txt
   ```

   If you need to set up Python 3.10:
   ```bash
   pyenv install 3.10.1  # if not already installed
   pyenv local 3.10.1    # sets local version
   python3.10 --version  # verify it's 3.10.x
   ```

## Pipeline Commands

### Using Makefile (Recommended)

```bash
# Install dependencies
make install

# Run schema scan
make scan

# Build identity mapping
make idmap

# Compute traits from tracking data
make traits

# Train WR role model
make model_wr

# Train CB role model
make model_cb

# Run entire pipeline
make all
```

### Direct Python Commands

```bash
# Schema scan
python3.10 parquet_schema_scan.py

# Identity mapping (when implemented)
python3.10 src/idmap.py

# Trait engineering (when implemented)
python3.10 src/traits.py

# WR model training (when implemented)
python3.10 src/model_wr.py

# CB model training (when implemented)
python3.10 src/model_cb.py
```

## Output Structure

- `outputs/tables/` - CSV tables (leaderboards, player cards, DTV, id_map)
- `outputs/figures/` - Slide-ready visualizations
- `data/processed/` - Intermediate processed data files
- `configs/` - Configuration YAML files

## Project Structure

```
ShrineBowl/
├── src/              # Source code modules
├── configs/          # Configuration files
├── data/
│   └── processed/    # Processed intermediate data
├── outputs/
│   └── tables/       # Output CSV tables
├── practice_data/    # Raw practice tracking data
├── game_data/        # Raw game tracking data
└── requirements.txt  # Python dependencies
```

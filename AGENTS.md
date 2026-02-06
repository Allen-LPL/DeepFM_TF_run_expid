# AGENTS.md - Agentic Coding Guidelines for search_lf

## Project Overview
Machine learning repository for CTR (Click-Through Rate) prediction using TensorFlow and the FuxiCTR library. Contains experiment execution scripts for deep learning models.

---

## Build / Lint / Test Commands

### Python Environment
```bash
# Check Python version (should be 3.8+)
python3 --version

# Install dependencies (if requirements.txt exists)
pip install -r requirements.txt

# Run a single script
python run_expid.py --config ./config/ --expid DeepFM_test --gpu 0
```

### Code Quality
```bash
# Format with black (if installed)
black *.py

# Lint with flake8
flake8 *.py --max-line-length=100

# Type check with mypy
mypy *.py
```

### Running Single Test
```bash
# Run specific test file (when tests exist)
python -m pytest path/to/test_file.py -v

# Run specific test function
python -m pytest path/to/test_file.py::test_function_name -v

# Run with coverage
python -m pytest path/to/test_file.py --cov=src --cov-report=term-missing
```

---

## Code Style Guidelines

### File Structure
- **Copyright Header**: Include Apache 2.0 license header at the top of every file
- **Shebang**: Optional for library files, use `#!/usr/bin/env python3` for executables
- **Encoding**: UTF-8 (default, no need to declare)

### Import Order
```python
# 1. Standard library imports
import os
import sys
import logging
import argparse
from datetime import datetime
from pathlib import Path

# 2. Third-party imports
import tensorflow as tf

# 3. Local application imports
from fuxictr.utils import load_config, set_logger
import src as model_zoo
```

### Formatting
- **Line Length**: 100 characters maximum
- **Indentation**: 4 spaces (no tabs)
- **Quotes**: Single quotes for strings, double quotes for docstrings
- **Trailing Commas**: Use in multi-line structures

### Naming Conventions
- **Variables**: `snake_case` (e.g., `experiment_id`, `data_dir`)
- **Classes**: `PascalCase` (e.g., `FeatureMap`, `TFRecordDataLoader`)
- **Functions**: `snake_case` (e.g., `load_config`, `seed_everything`)
- **Constants**: `UPPER_SNAKE_CASE` (e.g., `DEFAULT_SEED`)
- **Private**: Prefix with underscore (e.g., `_internal_helper`)

### Type Hints
- Use type hints for function arguments and return values when practical
- Use `typing` module for complex types (Dict, List, Optional, etc.)
```python
def load_config(config_dir: str, experiment_id: str) -> dict:
    pass
```

### Docstrings
- Use triple single quotes for module-level docstrings
- Include usage examples for CLI scripts
```python
''' Usage: python run_expid.py --config {config_dir} --expid {experiment_id} --gpu {gpu_device_id}
'''
```

### Error Handling
- Use try-except blocks for file operations and external API calls
- Log errors using the `logging` module
- Prefer specific exceptions over bare `except:`
```python
import logging
try:
    result = risky_operation()
except FileNotFoundError as e:
    logging.error(f"Config file not found: {e}")
    raise
```

### Logging
- Use the `logging` module, not print statements
- Set up logger via `set_logger()` from fuxictr.utils
- Log levels: INFO for progress, DEBUG for details, ERROR for failures
```python
logging.info("Params: " + print_to_json(params))
logging.error(f"Failed to load: {e}")
```

---

## TensorFlow / ML Specifics

### GPU Configuration
```python
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpu_index >= 0:
    tf.config.set_visible_devices(gpus[gpu_index], 'GPU')
    tf.config.experimental.set_memory_growth(gpus[gpu_index], True)
```

### Memory Management
- Use `gc.collect()` after deleting large objects
- Delete data generators after use to free memory
```python
del train_gen, valid_gen
gc.collect()
```

### Model Loading
```python
model_class = getattr(model_zoo, params['model'])
model = model_class(feature_map, **params)
```

---

## Common Patterns

### CLI Argument Parsing
```python
parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default='./config/', help='The config directory.')
parser.add_argument('--expid', type=str, required=True, help='The experiment id to run.')
parser.add_argument('--gpu', type=int, default=-1, help='The gpu index, -1 for cpu')
args = vars(parser.parse_args())
```

### File Path Handling
```python
from pathlib import Path
# Use Path for cross-platform compatibility
data_dir = os.path.join(params['data_root'], params['dataset_id'])
result_filename = Path(args['config']).name.replace(".yaml", ".csv")
```

---

## External Dependencies
- **TensorFlow**: Deep learning framework
- **FuxiCTR**: CTR prediction library (`fuxictr` package)
- **NumPy**: Array operations (via TensorFlow)
- **Standard Library**: argparse, logging, pathlib, datetime, gc

---

## Notes
- This is a minimal repository focused on running experiments
- No existing test suite - add tests in `tests/` directory if needed
- No CI/CD configuration detected
- No existing Cursor rules (.cursorrules) or Copilot instructions found

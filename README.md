# Gravitational Lensing Simulator

## Environment Setup

This project uses Python and uv for dependency management.

## Requirements

Python

uv

## Installation

Clone the repository and enter the project directory:

git clone https://github.com/tzu-hsuan-lin/Gravitational_Lensing_Project.git

cd Gravitational_Lensing_Project

Create a virtual environment and install the required dependencies:

uv venv

uv pip install -r requirements.txt

## Run the application

```bash
uv run python -m streamlit run app.py
```

The current application implements the forward-lensing workflow. The inverse source-reconstruction section is intentionally deferred until the forward workflow is complete and validated, following `SPEC.md`.

## Tests

```bash
uv run --python .venv/bin/python pytest -v -W error
```

The visualization modules use Matplotlib for the lens-plane potential and image views, and Plotly for the interactive 3D spatial scene.

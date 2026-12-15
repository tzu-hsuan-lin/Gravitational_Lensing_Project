# Gravitational Lensing Simulator

## Run the application

From the project directory, install the dependencies listed in `requirements.txt`, then run:

```bash
streamlit run app.py
```

The current application implements the forward-lensing workflow. The inverse source-reconstruction section is intentionally deferred until the forward workflow is complete and validated, following `SPEC.md`.

## Tests

```bash
pytest -v -W error
```

The visualization modules use Matplotlib for the lens-plane potential and image views, and Plotly for the interactive 3D spatial scene.

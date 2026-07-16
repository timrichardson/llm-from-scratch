# LLM From Scratch

Project workspace for following *Build a Large Language Model (From Scratch)* by Sebastian Raschka.

## Environment

Python virtual environment: `.venv`

Python version: `3.13.14`

Installed packages are tracked in `requirements.txt`.

Development tools are tracked in `requirements-dev.txt`.

## Usage

Activate the environment:

```bash
source .venv/bin/activate
```

Verify PyTorch:

```bash
python -c "import torch; print(torch.__version__)"
```

Install dependencies again if needed:

```bash
python -m pip install -r requirements.txt
```

Install development tools, including BasedPyright:

```bash
python -m pip install -r requirements-dev.txt
```

Run BasedPyright from the terminal:

```bash
basedpyright
```

## Zed

Project-specific Zed settings live in `.zed/settings.json`.

Zed should detect `.venv` automatically. If it does not, use Zed's toolchain selector and choose this project's `.venv` Python interpreter.

Python diagnostics are configured through BasedPyright using `pyrightconfig.json`.

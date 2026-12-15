# Developing Workflow

## Actions

Various actions, such as testing, building docs, and more are coordinated using  the `just` tool. To install `just`, refer to the [project's documentation](https://github.com/casey/just).

An overview of the available actions are shown below
```text
$ just --list
Available recipes:
    build       # Build the package with uv
    clean       # Remove build artifacts
    docs        # Build documentation with Sphinx
    doctests    # Run doctests in documentation
    install-dev # Install the python package for development work
    linkcheck   # Check documentation links
    test *ARGS  # Run tests using pytest
```

## Development Setup

1. [Setting up `uv`](#python-environments-with-uv)
2. [Install `ruff`](#installing-ruff)
3. [Install `pre-commit`](#installing-pre-commit-optional) (optional)
4. [Install `just`](#install-just)
5. [Install `leads-foundry`](#install-leads-foundry)


## Python Environments with `uv`

`leads-foundry` is tested across multiple Python versions (3.11+), `uv` is used to manage multiple these environments. 

To install `uv`, follow the instructions from the [official documentation](https://docs.astral.sh/uv/getting-started/installation/) for your platform.

## Installing `ruff`

`ruff` is an incredibly fast linter and formatter for python projects, to install run:

```sh
uv tool install ruff
```

## Installing `pre-commit` (optional)

`pre-commit` helps run scripts before committing code to ensure certain guarantees about formatting, security, etc. 

Using `pre-commit` is often a personal preference. For this reason it is optional for local development, as the associated checks will be checked before merging.

To install:

```sh
uv tool install pre-commit
```

To install pre-commit hooks:
```sh
pre-commit install
```

Or, if you want to remove local pre-commits

```sh
pre-commit uninstall
```

## Install `just`

Just is a command runner for repositories. Install following the  [official instructions](https://github.com/casey/just).  

## Install `leads-foundry`

Create a python virtual environment for development using `uv` (recommended)

```sh
uv venv
source .venv/bin/activate
uv pip install -e '.[test,docs]'
```

The quotes are required in `zsh` (the default shell on macOS), which otherwise treats the square brackets as a filename pattern and fails with `no matches found`. Verify the install with `which pytest`, which should point inside `.venv/bin/`.

# Run tests using pytest
test *ARGS:
    pytest {{ARGS}}

# Build the package with uv
build:
    uv build

# Run pre-commit checks
pre *ARGS:
    uv run pre-commit run {{ARGS}}

# Remove build artifacts
clean:
    rm -rf build dist docs/_build
    rm -rf src/*.egg-info

# Build documentation with Sphinx
docs:
    uv run sphinx-build --color -b html -d docs/_build/doctrees docs docs/_build/html

# Run doctests in documentation
doctests:
    uv run sphinx-build --color -b doctest -d docs/_build/doctrees docs docs/_build/doctest

# Check documentation links
linkcheck:
    uv run sphinx-build --color -b linkcheck -d docs/_build/doctrees docs docs/_build/linkcheck

# Clean experiment
cleanexperiment:
    #!/usr/bin/env bash
    set -euo pipefail
    cd {{invocation_directory()}}
    echo "Are you sure you want to delete logs/, mlruns/, and mlflow.db? (y/n)"
    read confirmation
    if [ "$confirmation" = "y" ]; then
        rm -rf logs/ mlruns/ mlflow.db
        echo "Deleted logs/, mlruns/, and mlflow.db"
    else
        echo "Deletion canceled."
    fi

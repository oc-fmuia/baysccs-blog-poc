# Contributing

Thanks for your interest in BaySCS!

## Development Setup

```bash
# Clone repo
git clone https://github.com/oc-fmuia/baysccs-blog-poc.git
cd baysccs-blog-poc

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install development tools (optional)
pip install black ruff pytest jupyter jupytext
```

## Code Style

We use:
- **Black** for code formatting
- **Ruff** for linting
- **Type hints** for function signatures

```bash
# Format code
black src/ notebooks/

# Lint
ruff check src/ notebooks/
```

## Running Tests

```bash
pytest tests/  # When test suite is added
```

## Making Changes

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes
3. Format and lint: `black src/` && `ruff check src/`
4. Commit with descriptive message: `git commit -m "feat: Add new feature"`
5. Push: `git push origin feature/your-feature`
6. Open a pull request

## Commit Message Format

We follow [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` A new feature
- `fix:` A bug fix
- `docs:` Documentation changes
- `style:` Code style changes (formatting, etc.)
- `refactor:` Code refactoring without behavior changes
- `test:` Adding or updating tests
- `chore:` Maintenance tasks, dependency updates

**Example:**
```
feat: Add hierarchical Bayesian model for multi-SKU demand

- Implement HierarchicalDemandModel class
- Add tests for multi-product correlation
- Update README with multi-SKU examples
```

## Reporting Issues

If you find a bug or have a suggestion:

1. Check existing issues to avoid duplicates
2. Open an issue with:
   - Clear title and description
   - Steps to reproduce (for bugs)
   - Expected vs. actual behavior
   - Your environment (Python version, OS, etc.)

## Questions?

Feel free to open a discussion or reach out on the PyMC Discourse.

---

Happy coding!

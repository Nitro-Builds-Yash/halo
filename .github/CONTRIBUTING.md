# Contributing to halo

Thanks for taking a look. Bug reports, ideas and pull requests are all welcome.

## Getting set up

```bash
git clone https://github.com/Nitro-Builds-Yash/halo && cd halo
pip install -e ".[dev,ui]"
pytest          # no API keys needed: LLM and search calls are mocked
ruff check .
```

The Rust extension is optional. To work on it, install [Rust](https://rustup.rs) and `maturin`, then `pip install ./crates/halo-native` and `cargo test --manifest-path crates/Cargo.toml`.

## Making a change

1. Open an issue first for anything bigger than a small fix, so we can agree on the approach.
2. Branch from `main` and keep the pull request focused on one thing.
3. Add or update tests. If you touch retrieval, run `python -m evals.retrieval_eval` and say in the PR whether the numbers moved.
4. Update `README.md` or `.env.example` if you add a setting, and add a line to `CHANGELOG.md`.

CI runs the tests, the retrieval benchmark, the Rust build and a Docker smoke test on every pull request. It has to pass before anything is merged.

## Code style

- Python 3.11+, formatted and linted with `ruff`.
- Keep the Rust and Python versions of the native functions giving identical results; there are tests for that.
- Plain, specific names and comments. Explain why, not what.

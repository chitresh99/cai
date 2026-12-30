# Contributing

Bug reports and small, focused changes are welcome. For something large, open an issue first.

## Set up

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pyright
uv run pytest
```

The full test suite takes a few minutes. Run one file while you work, such as `uv run pytest tests/test_text.py`.

## Rules

- Type hints throughout, with `ruff` and `pyright` clean.
- A new effect, transition or generator needs a reference still in `tests/stills`. Make it with `CAI_UPDATE_STILLS=1 uv run pytest tests/test_effects.py -k NAME`, look at the image, and commit it.
- Every frame must be the same whatever order it is drawn in. [docs/design.md](docs/design.md) says why.
- Errors say what is wrong and how to fix it.
- Change the docs together with the code, and add a line to [CHANGELOG.md](CHANGELOG.md).
- A new dependency needs a measured reason, written in [docs/design.md](docs/design.md).
- Do not add footage, music, pictures or fonts unless their licence allows it. Say where they came from.

## Reporting a bug

Include the command, the whole error, your system and, if you can, the smallest `edit.py` that shows it.

By contributing, you agree that your work is under the [MIT licence](LICENSE).

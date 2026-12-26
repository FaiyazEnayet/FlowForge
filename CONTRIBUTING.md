# Contributing to FlowForge

Thanks for your interest in FlowForge. Contributions that make the
generators stronger, the evaluation sharper, or the documentation
clearer are all welcome.

## Getting set up

FlowForge targets Python 3.10 or newer. From a fresh clone:

```sh
python -m pip install -r requirements.txt
python -m pip install -r portfolio_ui/requirements.txt
python -m pytest tests -q
```

The test suite is the same one CI runs on every pull request
(`python -m pytest tests/ -q` on Python 3.12), so a green local run is a
good predictor of a green CI run. For a CPU-only PyTorch install, see
the note at the top of `requirements.txt`.

## How to contribute

1. For a small fix, open a pull request directly. For a larger change,
   a new model family, a new evaluation protocol, or anything that
   changes reported numbers, please open an issue first so the design
   can be agreed before code is written.
2. Fork the repository, create a branch from `main`, and keep the change
   focused on one thing.
3. Add or update tests with your change. Bug fixes need a regression
   test that fails on the old behavior and passes with the fix.
4. Update the documentation in the same pull request when behavior
   changes, including the README and `CHANGELOG.md` where they state
   the behavior you changed.
5. Make sure `python -m pytest tests -q` passes, then open the pull
   request against `main` with a clear description of what changed and
   why.

## Research standards

FlowForge is research code, and its results only mean something if the
evaluation stays honest. Contributions are held to the same standard as
the existing code:

- **Causality first.** Conditioning, features, and regime labels may
  only use data from before the window being generated or scored.
  Anything that reads the target window, a later session, or future
  rows to inform an earlier decision is leakage and will not be merged.
- **Splits stay disjoint.** Whole recording sessions go to train,
  validation, or test, never split across them, and standardization
  statistics come from the training split only.
- **Frozen protocols stay frozen.** Where a study fixes its protocol in
  advance, the protocol does not change after results are seen. New
  questions get new studies, reported alongside the old ones.
- **Numbers carry their context.** Reported results state the split,
  the population, and the seed, and fixture numbers are labeled as
  fixtures rather than compared with real-data results.
- **Baselines get a fair fight.** A new method is compared against the
  existing baselines under identical splits, conditioning information,
  and tuning entitlement.

## Data policy

Please do not include raw market recordings, reconstructed order-book
records, or generated sequences in pull requests. The recordings behind
FlowForge are not redistributed with this repository, and derived data
carries licensing constraints that code does not. Code, tests with small
synthetic fixtures, aggregate results, and documentation are all
welcome. If your change needs data to demonstrate, use a synthetic
fixture with known ground truth, as the existing tests do.

## Code style

Match the style of the surrounding code: plain Python, clear names,
docstrings that state what a function guarantees, and tests that pin
behavior with known answers where possible. There is no separate
formatter config in the repository, so consistency with nearby code is
the guide.

## Conduct

Be respectful and constructive in issues and pull requests. Critique
code and evidence, not people. GitHub's community standards apply:
https://docs.github.com/en/site-policy/github-terms/github-community-guidelines

## Security issues

Please do not report vulnerabilities in public issues. See
[SECURITY.md](SECURITY.md) for the private reporting route.

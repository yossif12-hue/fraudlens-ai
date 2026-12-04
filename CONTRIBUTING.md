# Contributing

Keep pull requests focused and preserve the product's human-review, synthetic-demo framing. Do not introduce a claim that metrics are production-validated unless there is a documented, lawfully sourced, representative holdout evaluation and an approved review.

Before opening a pull request, install dependencies from `requirements.txt` and run `python -m pytest`. Add tests for new schema constraints, model behavior and API inputs. Never commit transaction data, customer records, credentials, environment files, trained artifacts, or uploads. Document new feature columns and their units/ranges in README and the sample CSV.

Created by Yossif Alkfas.

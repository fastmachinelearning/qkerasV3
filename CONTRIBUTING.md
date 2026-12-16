# How to Contribute

We'd love to accept your patches and contributions to QKerasV3.
There are just a few small guidelines you need to follow.

## Getting help and reporting bugs

Questions, bug reports and feature requests go to
[GitHub Issues](https://github.com/fastmachinelearning/qkerasV3/issues).
For a bug, please include the QKerasV3, Keras and backend versions
(`KERAS_BACKEND` = tensorflow, jax or torch), your Python version and a minimal
example that reproduces the problem. Improvements to the documentation and
tutorials are just as welcome as code.

## Development setup

```bash
git clone https://github.com/fastmachinelearning/qkerasV3.git
cd qkerasV3
pip install -r requirements.txt
pip install -e .
```

Run the tests on the backend you are working on (CI runs all three):

```bash
KERAS_BACKEND=tensorflow pytest tests/
KERAS_BACKEND=jax        pytest tests/
KERAS_BACKEND=torch      pytest tests/
```

Lint with Ruff (configuration in `pyproject.toml`):

```bash
ruff check --fix .
```

## Pull Request

All submissions, including submissions by project members, require review.
We use GitHub pull requests for this purpose.
Consult [GitHub Help](https://docs.github.com/en/pull-requests) for more information on using pull requests.

1. In the pull request description, clearly document all changes made and the expected behavior.
2. If you are introducing new functionality, add at least one unit test under the `tests` folder and make sure it passes on all three backends before you submit the pull request.
3. Similarly, if you are fixing a bug, add at least one unit test under the `tests` folder such that the main branch fails the test and your branch passes the test.
4. Run `ruff check` on the files that you have edited.
5. If you add a layer or quantizer, update the backend support matrices in `README.md` and `docs/source/index.rst`, and add an entry to `CHANGELOG`.
6. Submit the pull request to the [main](https://github.com/fastmachinelearning/qkerasV3) branch.

## Code Reviews

We will review your contribution and, if any additional fixes or modifications are necessary, may provide feedback to guide you.
When accepted, your pull request will be merged to the repository.

## Use of AI tools

Usage of AI tools in development for QKerasV3 is generally allowed. However, we require all contributors to adhere to the following guidelines:

- Contributed code must still be your own original work. It is your responsibility to make sure that the generated code is compatible with the [QKerasV3 license](LICENSE) (Apache-2.0), these contributor guidelines, and that it doesn't violate the license of either the AI tool or any third-party license obligations.
- The AI tool name and version must be disclosed in the pull request description.
- Ensure you have reviewed and fully understand the generated code and be prepared to explain the reasoning behind it during review.
- AI coding agents tend to be very verbose. Please review generated code and especially comments and trim unnecessary clutter.
- Numbers, logs and test results quoted in a pull request or issue must come from runs you actually performed, not from tool output that was never executed.
- Do not spam the repository with issues and pull requests for problems that have no likelihood of appearing in real world applications.

Do not credit an AI tool as an author of a commit. Authorship carries copyright, which a tool cannot hold, and
such trailers distort contributor statistics. Some assistants add `Co-authored-by` trailers automatically;
remove them before opening the pull request. Disclosure belongs in the pull request description, where a
reviewer will read it.

Submissions that appear unreviewed or copied directly from an AI tool without proper understanding may be returned for revision or declined.

## Maintenance and governance

QKerasV3 is maintained by Marius Snella Köppel (ETH Zurich), Niklas Firle and
Mattia Cerrato (JGU Mainz). Maintainers review pull requests and triage issues
on a best-effort basis; we aim to respond within two weeks. Releases follow
semantic versioning, are tagged on GitHub, published to PyPI as `qkeras-v3`
and summarized in `CHANGELOG`.

## Code of Conduct

In the interest of fostering an open and welcoming environment, we as
contributors and maintainers pledge to make participation in our project and
our community a harassment-free experience for everyone, regardless of age, body
size, disability, ethnicity, sex characteristics, gender identity and expression,
level of experience, education, socio-economic status, nationality, personal
appearance, race, religion, or sexual identity and orientation.

### Our Standards

Examples of behavior that contributes to creating a positive environment
include:

* Using welcoming and inclusive language
* Being respectful of differing viewpoints and experiences
* Gracefully accepting constructive criticism
* Focusing on what is best for the community
* Showing empathy towards other community members

Unacceptable behavior can be reported to the maintainers at mkoepp@phys.ethz.ch.

### Attribution

This Code of Conduct is adapted from the [Contributor Covenant](https://www.contributor-covenant.org), version 1.4,
available at https://www.contributor-covenant.org/version/1/4/code-of-conduct.html

For answers to common questions about this code of conduct, see
https://www.contributor-covenant.org/faq

# When one character counts twice: testing Unicode parity across Python and JavaScript

*How a difference in string semantics turned a $7.50 estimate into a $15 estimate, and what that teaches us about budget guardrails.*

A budget check is only useful when it makes the same decision wherever it runs. If a command-line tool says a workflow fits within its budget, but its web counterpart says the same workflow exceeds it, a developer has to choose which interface to trust.

That was a real correctness issue in [Agent Cost Guard](https://github.com/iiankitsingh/agent-cost-guard), an offline utility for estimating the token cost of an agent workflow before it runs. The browser and Python CLI used the same broad estimation strategy, but differed in how they interpreted text. A regression fixture made the effect measurable without calling a model or spending any money.

## One prompt, two estimates

The fixture contains 12,000 copies of the smiling face emoji (😀), with no separators. The scenario assumes the same input for 10,000 hypothetical runs, zero output tokens and a $10 budget. It uses the cheapest entry in the project's example model price table: $0.25 per million input tokens. This is a test rate, not a current provider quote.

| Implementation | Estimated input tokens per run | Estimated total | $10 cap |
| --- | ---: | ---: | --- |
| Python CLI | 3,000 | $7.50 | Within |
| Browser before correction | 6,000 | $15.00 | Over |
| Browser after correction | 3,000 | $7.50 | Within |

These numbers are reproducible outputs of the estimator, not actual model usage or billing. The original difference was large enough to produce contradictory budget decisions.

The mathematical explanation is straightforward. With 3,000 estimated tokens per run, 10,000 runs consume 30 million estimated tokens. At the example rate of $0.25 per million, the result is $7.50. Doubling the token estimate doubles the cost. A small difference in the counting layer becomes significant when it is repeated across many planned iterations.

## What does a character actually mean?

Python's string length measures Unicode code points. JavaScript's string length measures UTF-16 code units. For a simple Latin letter, the two counts agree. An emoji such as 😀 is outside Unicode's Basic Multilingual Plane; its UTF-16 representation requires two code units.

Neither language is incorrect. The problem arises when two implementations use these language-specific definitions of length as if they represented the same quantity.

For the synthetic fixture, Python sees 12,000 code points, while the earlier JavaScript implementation saw 24,000 code units. Agent Cost Guard estimates tokens by taking the larger of two quantities: the character count divided by four, or the whitespace-delimited word count divided by 0.75. In this particular input, there is only one uninterrupted word, so the character term determines the result.

The browser fix iterates over Unicode code points rather than using the native string length directly. JavaScript's string iterator treats a valid surrogate pair as one code point, matching the relevant Python behavior for well-formed Unicode input. The same count is used for the displayed statistics and long-line warning threshold.

This is still not a count of what someone visually perceives as characters. A letter followed by a combining accent, or an emoji sequence connected by a zero-width joiner, can contain multiple code points and look like one symbol. The choice of counting unit is deliberate: reproducing the existing estimator's semantics, not inventing a new one.

## Whitespace and rounding are part of the contract

Counting code points was necessary, but it was not enough. Python and JavaScript also differ in which Unicode characters their standard regular expressions treat as whitespace. A next-line character (U+0085), for example, acts as a word separator in Python's expression but not in JavaScript's default one. The byte-order mark (U+FEFF) illustrates the opposite distinction.

The browser now uses a defined whitespace set aligned with the Python estimator. That matters whenever the word-based estimate exceeds the character-based one.

The third adjustment concerns exact half-way values. Python rounds ties to the nearest even integer; JavaScript's ordinary rounding moves positive ties upward. For example, 10 consecutive ASCII characters produce a character-based estimate of 2.5. Python returns 2; the earlier browser would return 3. The corrected browser reproduces half-even rounding for the nonnegative token estimate.

The [published fix](https://github.com/iiankitsingh/agent-cost-guard/commit/913cf9fb30d6cfbe0286b2613e8637da0d7b9c7a) therefore defines consistent counting, word boundaries and tie-breaking. It preserves the existing Python estimation formula.

## Test the interface that people actually use

A useful test suite should exercise more than an isolated helper. The new [browser regression tests](https://github.com/iiankitsingh/agent-cost-guard/blob/913cf9fb30d6cfbe0286b2613e8637da0d7b9c7a/tests/test_browser.mjs) load the production script from the HTML file into Node's VM with a minimal document interface, and invoke the actual Python CLI in a subprocess. They compare token counts, visible statistics and the budget decision. Cases include ASCII, Hindi text, combining marks, zero-width-joiner emoji sequences, rounding ties and unusual whitespace.

This strategy does not simulate every aspect of a full browser. It does, however, run the same calculation and output code that powers the web demo, rather than duplicating its implementation in the test. All 11 Python tests and three Node tests passed locally; the updated CI and GitHub Pages deployment also completed.

The tests use Python 3 and Node.js 22 or newer. From the [repository](https://github.com/iiankitsingh/agent-cost-guard), check out the published commit and run:

```bash
git checkout 913cf9fb30d6cfbe0286b2613e8637da0d7b9c7a
python3 -m unittest discover -s tests -v
node --test tests/test_browser.mjs
```

## What this fix does not establish

Matching estimates across interfaces does not make the heuristic an accurate tokenizer for every model or language. Provider tokenization and prices can differ, and the CLI supports specific model selection and custom price tables that the web demo does not. The [README](https://github.com/iiankitsingh/agent-cost-guard/blob/913cf9fb30d6cfbe0286b2613e8637da0d7b9c7a/README.md) documents those limits. Sub-cent monetary rounding at a budget boundary is a separate issue, not fixed by this change.

The point is to make the stated rule consistent and verifiable. For an automated budget guard, agreeing on what the inputs mean is the first layer of reliability. Exact tokenization, current provider pricing and billing-grade decimal arithmetic are separate layers.

*This engineering case study was prepared with automated development assistance. The example is synthetic; no model requests or charges were made.*

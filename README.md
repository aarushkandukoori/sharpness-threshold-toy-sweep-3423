# Sampling Sharpness and the Voting Threshold for Set Outputs

A synthetic toy that holds the candidate pool and gold count fixed and varies only sampling temperature. It tracks how vote frequencies drift from correctness, how F1 at one half changes, and where the F1-optimal keep threshold lands.

Inspired by Kotte, Sample Frequencies Are Not Probabilities: Label-Free Thresholds for Set-Valued Self-Consistency (arXiv:2612.13423). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/sharpness-threshold-toy-sweep-3423/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Samples drawn per input | 20 |
| Number of temperatures tested | 18 |
| Temperatures where best threshold is below one half | 18 |
| Best keep threshold at temperature 0.4 (vote share) | 0.45 |
| F1 gain over one half at temperature 0.4 | 0.0004 |
| Overconfidence gap at temperature 0.4 | 0.1835 |
| Best keep threshold at temperature 1.0 (vote share) | 0.4 |
| F1 gain over one half at temperature 1.0 | 0.0046 |
| Overconfidence gap at temperature 1.0 | 0.0787 |
| Best keep threshold at temperature 1.8 (vote share) | 0.45 |
| F1 gain over one half at temperature 1.8 | 0.0061 |
| Overconfidence gap at temperature 1.8 | 0.0239 |

- In this toy run, sharper sampling made vote frequencies more overconfident. The overconfidence gap was +0.210 at temperature 0.30 and fell to +0.021 at temperature 2.00.
- F1 at the default threshold of one half dropped as sampling got flatter, from 0.723 at temperature 0.30 to 0.674 at temperature 2.00.
- The F1-optimal threshold sat at 0.45 or 0.40 at all 18 temperatures, with no clear trend.
- The F1 gain from the best threshold over one half was small, from +0.000 to +0.010 (0.0004 at temperature 0.40). With gains this small, the exact threshold picked at each temperature, and the fact that it sat below one half, should not be read as an effect.
- So in this toy, temperature moved calibration and F1 at one half clearly, while the choice of threshold made little difference. The toy cannot say how a real model behaves.

## Limits

- This is a toy illustration on synthetic data the script generates. It says nothing about real models or real tasks.
- It is a single run with fixed latent scores. The F1 gains are at most +0.010, so the exact threshold picked at each temperature is likely noise.
- The gold count is fixed by design, and the toy does not estimate it from samples or compute theta_self.
- It does not use the paper's data or test the paper's method. It only illustrates the setting in a simple form.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu

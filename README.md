# Sample Complexity of Gaussian Location Estimation under Bounded Mean Shifts

Brandon Yee (Boston University), Jacob Crainic (University of Florida). Nyx(ius) Labs.

Preprint, not peer reviewed. The paper is in `paper/main.tex` (compiled: `paper/main.pdf`).

## Abstract

When a fraction alpha < 1/2 of the observations of N(mu,1) may be displaced by shifts of any size, estimating mu to accuracy eps takes exp(Theta_alpha(1/eps^2)) observations, as Kotekal and Gao (2025) showed; if every shift lies in [-r,r] for a fixed r, the cost falls to exp(Theta_alpha((r/eps) ln(1/eps))). For fixed alpha and r we obtain this exponent to two terms, with ln n*(eps) = (2 r phi_0/eps)(ln(1/eps) + ln(8 phi_0/(e r))) + O(eps^(-1/2)), where phi_0 = arcsin(alpha/(1-alpha)). We also give the order of ln n* at every radius r that may depend on eps. One polynomial gives both bounds: the extremal property of the rescaled Chebyshev polynomial inside [-1,1] yields in closed form the largest degree to which a relaxed model can match moments, and its unbiased Hermite estimate is the test statistic.

(Abridged and written in plain text; the full abstract is in the paper.)

## Contents

- `paper/main.tex`, `paper/arxiv.sty`, `paper/main.pdf`: the paper, one LaTeX file with the preprint style file. Build with `cd paper && tectonic main.tex` (or pdfLaTeX, three passes).
- `scripts/` holds the numerical checks and their outputs cited in the paper (see `scripts/README.txt`; Python 3 with numpy, scipy, mpmath, sympy). Run each script from its own folder.
- `CITATION.cff`, `.zenodo.json`: citation and Zenodo metadata.

## Licence

Paper text and figures: CC BY 4.0 (`LICENSE`). Code in `scripts/`: MIT (`scripts/LICENSE`).

## Citation

Zenodo record: https://doi.org/10.5281/zenodo.25400138 (v1.0.0, deposited from the files in this repo). See `CITATION.cff`.

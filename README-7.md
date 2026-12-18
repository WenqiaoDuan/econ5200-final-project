# Should Homebuyers Pay More for Homes in Higher-Scoring School Districts in Massachusetts?

ECON 5200 Final Project — Wenqiao Duan

## Objective

I examine whether being located on the higher-scoring side of a school district boundary is associated with higher assessed property values in Massachusetts, and whether this difference is large enough to justify a 5% property premium.

## Methodology

- I match single-family residential properties built between 2010 and 2025 with school district boundaries and average Grade 10 mathematics scores from the Massachusetts Comprehensive Assessment System (MCAS).
- I construct an initial sample of properties within 1,500 meters of school district boundaries.
- I use Geographic Regression Discontinuity (RD) with an automatically selected estimation bandwidth of 401.878 meters and cluster standard errors by school district boundary.
- I use a density test, bandwidth sensitivity tests, covariate continuity tests, and a municipal placebo test to examine the identification assumptions.
- I use housing size as a benchmark for a sensitivity analysis.
- I build a Streamlit dashboard that reads the saved estimates and lets homebuyers change the reference property value, selected premium, and assumed hidden bias without fitting a new model.

## Key Findings

| Statistic | Result |
|---|---:|
| Initial RD sample | 38,234 |
| Effective RD sample | 10,677 |
| Baseline RD estimate per property | $286,647.56 |
| Clustered conventional standard error | $87,895.76 |
| Robust 95% confidence interval | [$119,639.03, $462,523.99] |
| Robust p-value | 0.000876 |
| Optimal bandwidth | 401.878 meters |
| Housing size discontinuity | 408.08 sq. ft. |
| Municipal placebo RD estimate | -$63,386.43 |
| Municipal placebo robust p-value | 0.709919 |
| Estimated housing size contribution | $212,691.47 (74.20%) |
| Adjusted estimate under the housing size benchmark | $73,956.09 |
| Conditional adjusted 95% confidence interval | [-$93,052.43, $249,832.53] |

The baseline estimate is positive and statistically significant, but housing size changes significantly at the boundary. The municipal placebo test does not rule out municipal-level confounding. Under the sensitivity analysis assumptions, the adjusted confidence interval includes zero.

I recommend that homebuyers consider school quality but compare housing size, property taxes, and neighborhood characteristics before paying a 5% premium. The estimates are local to the sampled boundaries and refer to assessed property values, not actual sale prices. They provide suggestive evidence rather than a confirmed causal effect of school quality.

## Data Sources

Use the same original data snapshots as those used in my analysis. Save the following four files in a folder named `data/` at the repository root.

| Required file | Source |
|---|---|
| `MassGIS_L3_Parcels_gdb.zip` | [MassGIS Property Tax Parcels](https://www.mass.gov/info-details/massgis-data-property-tax-parcels); [project GitHub Release](https://github.com/WenqiaoDuan/econ5200-final-project/releases/tag/massgis-l3-parcels-v1.0) |
| `MCAS_Achievement_Results.csv` | [MCAS Achievement Results](https://educationtocareer.data.mass.gov/Assessment-and-Accountability/MCAS-Achievement-Results/i9w6-niyt/data) |
| `schooldistricts.zip` | [MassGIS Public School Districts](https://www.mass.gov/info-details/massgis-data-public-school-districts) |
| `towns.zip` | [MassGIS Municipalities](https://www.mass.gov/info-details/massgis-data-municipalities) |

The school district and municipality archives are also provided in the repository. Public sources may be updated, so using newer snapshots may produce different estimates.

## Reproduce the Results

From the repository root, install the dependencies in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

After placing the original data files in `data/`, run:

```bash
python -m src.analysis --data-dir data
```

This command runs the main analysis and writes `results.json`. The shared functions are in `src/analysis.py` and `src/__init__.py` identifies the Python package. The modular Colab notebook imports the shared functions and contains the additional robustness checks and figures.

To run the modular notebook in Google Colab, make the repository's `src/` folder available, place the original data in `/content/`, and run all cells in order. The notebook includes a download step for the property parcel archive from GitHub Releases.

The reference values above are from my original executed analysis. The refactored code has been checked for syntax, but a complete rerun against the original data has not yet been verified.

## Streamlit Dashboard

The dashboard uses `app.py` and `results.json` and does not fit a model.

To run the dashboard locally:

```bash
streamlit run app.py
```

[Open the live Streamlit dashboard](https://econ5200-wenqiao-duan.streamlit.app/)

## Video Presentation

[Watch my final project video on YouTube](https://youtu.be/amrZF93O3Gs)

## Peer Q&A

[GitHub Issues](https://github.com/WenqiaoDuan/econ5200-final-project/issues)

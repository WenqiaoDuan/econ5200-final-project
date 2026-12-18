"""Geographic RD analysis for ECON 5200, extracted from the final_project_me notebook.

Run from the repository root: python -m src.analysis --data-dir data
The dashboard only reads the generated JSON; it does not fit models.
"""
import argparse
import json
import zipfile
from pathlib import Path
from itertools import combinations

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import statsmodels.formula.api as smf
from rdrobust import rdrobust
from shapely.ops import unary_union

HOUSING_VARS = ["TOTAL_VAL", "RES_AREA", "YEAR_BUILT", "USE_CODE", "LOC_ID"]
MCAS_VARS = ["AVG_SCALED_SCORE", "DIST_CODE", "SY", "ORG_TYPE", "STU_GRP", "SUBJECT_CODE", "TEST_GRADE", "STU_CNT", "M_PLUS_E_PCT"]
PARCEL_VARS = ["LOC_ID", "geometry"]
SCHOOL_VARS = ["ORG4CODE", "ORG8CODE", "DISTRICT_N", "DISTRICT_T", "geometry"]


def extract_inputs(data_dir):
    """Extract the original archives and return the two geometry paths."""
    data_dir = Path(data_dir)
    with zipfile.ZipFile(data_dir / "MassGIS_L3_Parcels_gdb.zip", "r") as z:
        z.extractall(data_dir / "housing_data")
    with zipfile.ZipFile(data_dir / "schooldistricts.zip", "r") as z:
        z.extractall(data_dir / "schooldistricts")
    gdb_path = str(next((data_dir / "housing_data").rglob("*.gdb")))
    school_path = str(next((data_dir / "schooldistricts").rglob("SCHOOLDISTRICTS_POLY.shp")))
    return gdb_path, school_path


def load_inputs(data_dir, paths=None):
    data_dir = Path(data_dir)
    gdb_path, school_path = extract_inputs(data_dir) if paths is None else paths
    housing = pyogrio.read_dataframe(gdb_path, layer="L3_ASSESS")
    parcels = pyogrio.read_dataframe(gdb_path, layer="L3_TAXPAR_POLY")
    mcas = pd.read_csv(data_dir / "MCAS_Achievement_Results.csv")
    school_districts = pyogrio.read_dataframe(school_path)
    return housing, parcels, mcas, school_districts


def clean_housing(housing, housing_vars=HOUSING_VARS):
    # --- Housing sample rules ---

    print("Original observations:", len(housing))

    # Rule 1: Keep single-family residential properties
    housing_clean = housing.loc[
        housing["USE_CODE"].astype(str).str.strip().str.startswith("101"),
        housing_vars
    ].copy()

    print("Dropped non-single-family properties:",
          len(housing) - len(housing_clean))

    # Rule 2: Keep non-missing and positive property values
    before = len(housing_clean)

    housing_clean = housing_clean[
        housing_clean["TOTAL_VAL"].notna() &
        (housing_clean["TOTAL_VAL"] > 0)
    ]

    print("Dropped missing or invalid TOTAL_VAL:",
          before - len(housing_clean))

    # Rule 3: Keep non-missing and positive residential areas
    before = len(housing_clean)

    housing_clean = housing_clean[
        housing_clean["RES_AREA"].notna() &
        (housing_clean["RES_AREA"] > 0)
    ]

    print("Dropped missing or invalid RES_AREA:",
          before - len(housing_clean))

    # Rule 4: Keep properties built between 2010 and 2025
    before = len(housing_clean)

    housing_clean = housing_clean[
        housing_clean["YEAR_BUILT"].between(2010, 2025)
    ]

    print("Dropped missing construction years or years outside 2010-2025:",
          before - len(housing_clean))

    # Rule 5: Remove missing parcel identifiers
    before = len(housing_clean)

    housing_clean = housing_clean.dropna(subset=["LOC_ID"])

    print("Dropped missing LOC_ID:",
          before - len(housing_clean))

    # Final sample summary
    print("Total dropped observations:",
          len(housing) - len(housing_clean))

    print("Final housing observations:", len(housing_clean))
    return housing_clean


def clean_mcas(mcas, mcas_vars=MCAS_VARS):
    # --- MCAS sample rules ---

    print("Original MCAS observations:", len(mcas))

    mcas_clean = mcas[mcas_vars].copy()

    # Rule 1: Keep school years from 2010 to 2025
    before = len(mcas_clean)

    mcas_clean = mcas_clean[
        mcas_clean["SY"].between(2010, 2025)
    ]

    print("Dropped school years outside 2010-2025:",
          before - len(mcas_clean))


    # Rule 2: Keep public school district results
    before = len(mcas_clean)

    mcas_clean = mcas_clean[
        mcas_clean["ORG_TYPE"] == "Public School District"
    ]

    print("Dropped non-public-school-district observations:",
          before - len(mcas_clean))

    print("Remaining observations:", len(mcas_clean))


    # Rule 3: Keep all students
    before = len(mcas_clean)

    mcas_clean = mcas_clean[
        mcas_clean["STU_GRP"] == "All Students"
    ]

    print("Dropped student subgroup observations:",
          before - len(mcas_clean))

    # Rule 4: Keep Grade 10 students
    before = len(mcas_clean)

    mcas_clean = mcas_clean[
        pd.to_numeric(
            mcas_clean["TEST_GRADE"], errors="coerce"
        ) == 10
    ]

    print("Dropped other grades:",
          before - len(mcas_clean))

    # Rule 5: Keep mathematics scores only
    before = len(mcas_clean)

    mcas_clean = mcas_clean[
        mcas_clean["SUBJECT_CODE"] == "MATH"
    ]

    print("Dropped non-mathematics subjects:",
          before - len(mcas_clean))

    # Rule 6: Keep non-missing and positive scores
    before = len(mcas_clean)

    mcas_clean = mcas_clean[
        mcas_clean["AVG_SCALED_SCORE"].notna() &
        (mcas_clean["AVG_SCALED_SCORE"] > 0)
    ]

    print("Dropped missing or invalid scores:",
          before - len(mcas_clean))

    # Rule 7: Remove missing district identifiers
    before = len(mcas_clean)

    mcas_clean = mcas_clean.dropna(subset=["DIST_CODE"])

    print("Dropped missing district identifiers:",
          before - len(mcas_clean))

    # Final sample summary
    print("Total dropped observations:",
          len(mcas) - len(mcas_clean))

    print("Final MCAS observations:", len(mcas_clean))
    return mcas_clean


def average_school_scores(mcas_clean):
    # Calculate the equally weighted average mathematics score
    school_scores = (
        mcas_clean.groupby("DIST_CODE")["AVG_SCALED_SCORE"]
        .mean()
        .reset_index()
        .rename(columns={"AVG_SCALED_SCORE": "MathScore"})
    )
    return school_scores


def clean_schools(school_districts, school_vars=SCHOOL_VARS):
    # --- School district sample rules ---

    print("Original observations:", len(school_districts))

    schools_clean = school_districts[school_vars].copy()

    # Rule 1: Keep districts providing high school education
    before = len(schools_clean)

    schools_clean = schools_clean[
        schools_clean["DISTRICT_T"].isin(
            ["ReglHS", "MuniK12", "ReglK12"]
        )
    ]

    print("Dropped other district types:",
          before - len(schools_clean))

    # Rule 2: Keep valid district identifiers
    before = len(schools_clean)

    schools_clean = schools_clean[
        schools_clean["ORG8CODE"].notna() &
        (schools_clean["ORG8CODE"].astype(str).str.strip() != "")
    ]

    print("Dropped missing or empty district identifiers:",
          before - len(schools_clean))

    # Rule 3: Keep non-missing and non-empty geometries
    before = len(schools_clean)

    schools_clean = schools_clean[
        schools_clean.geometry.notna() &
        ~schools_clean.geometry.is_empty
    ]

    print("Dropped missing or empty geometries:",
          before - len(schools_clean))

    # Final sample summary
    print("Total dropped observations:",
          len(school_districts) - len(schools_clean))

    print("Final school district observations:",
          len(schools_clean))
    return schools_clean


def exclude_invalid_schools(schools_clean, school_districts, school_scores):
    # Rule 4: Remove invalid geometries
    before = len(schools_clean)

    schools_clean = schools_clean[
        schools_clean.geometry.is_valid
    ].copy()

    print("Dropped invalid geometries:",
          before - len(schools_clean))

    print("Final school district observations:",
          len(schools_clean))

    # Identify excluded school districts
    excluded_schools = school_districts[
        school_districts["DISTRICT_T"].isin(
            ["ReglHS", "MuniK12", "ReglK12"]
        ) &
        ~school_districts.geometry.is_valid
    ]

    excluded_codes = (
        excluded_schools["ORG8CODE"]
        .astype("string")
        .str.strip()
        .str.zfill(8)
        .tolist()
    )

    print("Excluded district codes:", excluded_codes)

    # Standardize district identifiers
    school_scores["DIST_CODE"] = (
        school_scores["DIST_CODE"]
        .astype("Int64")
        .astype("string")
        .str.zfill(8)
    )

    # Remove scores from excluded districts
    before = len(school_scores)

    school_scores = school_scores[
        ~school_scores["DIST_CODE"].isin(excluded_codes)
    ].copy()

    print("Dropped excluded school districts:",
          before - len(school_scores))

    print("Remaining school scores:", len(school_scores))
    return schools_clean, school_scores, excluded_schools, excluded_codes


def match_school_scores(school_scores, schools_clean):
    # Keep MCAS scores for eligible geographic school districts
    before = len(school_scores)

    school_scores = school_scores[
        school_scores["DIST_CODE"].isin(schools_clean["ORG8CODE"])
    ].copy()

    print("Dropped unmatched MCAS districts:",
          before - len(school_scores))

    print("Remaining MCAS districts:", len(school_scores))
    return school_scores


def select_parcels(parcels, housing_clean, parcel_vars=PARCEL_VARS):
    # Keep parcels corresponding to the housing sample
    parcels_clean = parcels.loc[
        parcels["LOC_ID"].isin(housing_clean["LOC_ID"]),
        parcel_vars
    ].copy()

    print("Original parcel observations:", len(parcels))
    print("Selected parcel observations:", len(parcels_clean))
    return parcels_clean


def clean_parcels(parcels_clean):
    # Remove invalid parcel geometries
    before = len(parcels_clean)

    parcels_clean = parcels_clean[
        parcels_clean.geometry.is_valid
    ].copy()

    print("Dropped invalid geometries:",
          before - len(parcels_clean))

    print("Remaining parcel observations:",
          len(parcels_clean))

    print("Remaining invalid geometries:",
          (~parcels_clean.geometry.is_valid).sum())
    return parcels_clean


def merge_housing_parcels(housing_clean, parcels_clean):
    # --- Merge housing and parcel data ---



    housing_geo = housing_clean.merge(
        parcels_clean,
        on="LOC_ID",
        how="inner",
        validate="many_to_one"
    )

    housing_geo = gpd.GeoDataFrame(
        housing_geo,
        geometry="geometry",
        crs=parcels_clean.crs
    )

    print("Original housing observations:", len(housing_clean))

    print("Dropped unmatched housing observations:",
          len(housing_clean) - len(housing_geo))

    print("Remaining housing observations:", len(housing_geo))

    print("Final dataset shape:", housing_geo.shape)
    return housing_geo


def make_housing_points(housing_geo):
    # Create representative points for housing parcels

    housing_points = housing_geo.copy()

    housing_points["geometry"] = (
        housing_points.geometry.representative_point()
    )

    housing_points["_housing_row"] = range(len(housing_points))

    print("Housing observations:", len(housing_points))
    return housing_points


def match_housing_schools(housing_points, schools_clean):
    # Match housing properties to school districts

    housing_school = gpd.sjoin(
        housing_points,
        schools_clean,
        how="left",
        predicate="within"
    )

    # Check unmatched observations
    unmatched = housing_school["ORG8CODE"].isna()

    print("Unmatched housing observations:",
          unmatched.sum())

    # Remove unmatched observations
    housing_school = housing_school[~unmatched].copy()

    # Check multiple district matches
    ambiguous = housing_school["_housing_row"].duplicated(
        keep=False
    )

    print("Housing observations matched to multiple districts:",
          housing_school.loc[ambiguous, "_housing_row"].nunique())

    # Remove ambiguous matches
    housing_school = housing_school[~ambiguous].copy()

    housing_school = housing_school.drop(columns=["index_right"])

    print("Original housing observations:", len(housing_points))

    print("Total dropped observations:",
          len(housing_points) - len(housing_school))

    print("Remaining housing observations:", len(housing_school))

    print("Number of matched districts:",
          housing_school["ORG8CODE"].nunique())

    print("Final dataset shape:", housing_school.shape)
    return housing_school


def merge_housing_scores(housing_school, school_scores):
    # --- Merge housing data with MCAS mathematics scores ---

    before = len(housing_school)

    df = housing_school.merge(
        school_scores,
        left_on="ORG8CODE",
        right_on="DIST_CODE",
        how="inner",
        validate="many_to_one"
    )

    print("Housing observations before merging:", before)

    print("Dropped unmatched observations:",
          before - len(df))

    print("Final housing observations:", len(df))

    print("Final number of school districts:",
          df["DIST_CODE"].nunique())

    print("Final dataset shape:", df.shape)
    return df


def build_rd_sample(df, schools_clean, school_scores, bandwidth=1500):
    districts = schools_clean.merge(
        school_scores,
        left_on="ORG8CODE",
        right_on="DIST_CODE"
    ).reset_index(drop=True)

    rd_samples = []

    # Identify neighboring districts
    for i, a in districts.iterrows():
        for j in districts.sindex.query(a.geometry, predicate="intersects"):

            if j <= i:
                continue

            b = districts.iloc[j]

            # Identify shared boundary
            boundary = a.geometry.boundary.intersection(
                b.geometry.boundary
            )

            if boundary.geom_type == "GeometryCollection":
                boundary = unary_union([
                    g for g in boundary.geoms
                    if g.geom_type in ["LineString", "MultiLineString"]
                ])

            if boundary.length == 0 or a.MathScore == b.MathScore:
                continue

            # Select housing on both sides
            sample = df[
                df["ORG8CODE"].isin([a.ORG8CODE, b.ORG8CODE])
            ].copy()

            # Construct distance
            sample["distance"] = sample.geometry.distance(boundary)

            # Keep housing within the candidate sample range
            sample = sample[sample["distance"] <= bandwidth].copy()

            # Construct treatment group
            sample["treated"] = (
                sample["MathScore"] > min(a.MathScore, b.MathScore)
            ).astype(int)

            # Construct boundary identifier
            sample["boundary_id"] = f"{a.ORG8CODE}_{b.ORG8CODE}"

            rd_samples.append(sample)

    # Combine all boundary samples
    rd_data = pd.concat(rd_samples, ignore_index=True)

    # Keep the nearest boundary for each housing observation
    rd_data = rd_data.sort_values(
        ["distance", "boundary_id"]
    ).drop_duplicates("_housing_row")

    # Keep boundaries with observations on both sides
    rd_data = rd_data.groupby("boundary_id").filter(
        lambda x: x["treated"].nunique() == 2
    )

    # Construct signed distance
    rd_data["running_variable"] = np.where(
        rd_data["treated"] == 1,
        rd_data["distance"],
        -rd_data["distance"]
    )
    return rd_data, districts


def prepare_geographic_data(housing, parcels, mcas, school_districts):
    """Use the same cleaning functions called by the notebook."""
    housing_clean = clean_housing(housing)
    mcas_clean = clean_mcas(mcas)
    school_scores = average_school_scores(mcas_clean)
    schools_clean = clean_schools(school_districts)
    schools_clean, school_scores, _, _ = exclude_invalid_schools(
        schools_clean, school_districts, school_scores)
    school_scores = match_school_scores(school_scores, schools_clean)
    parcels_clean = clean_parcels(select_parcels(parcels, housing_clean))
    housing_geo = merge_housing_parcels(housing_clean, parcels_clean)
    housing_points = make_housing_points(housing_geo)
    housing_school = match_housing_schools(housing_points, schools_clean)
    df = merge_housing_scores(housing_school, school_scores)
    return df, schools_clean, school_scores


def run_rd(data, outcome="TOTAL_VAL", h=None, b=None,
           running="running_variable", boundary="boundary_id"):
    """Automatic MSE bandwidth or supplied h/b; cluster by boundary."""
    settings = {"bwselect": "mserd"} if h is None else {"h": h, "b": b}
    return rdrobust(y=data[outcome], x=data[running], c=0,
                    cluster=pd.factorize(data[boundary])[0], **settings)


def local_sample(data, h):
    return data[data["running_variable"].abs() <= h].copy()


def rd_summary(result):
    return {
        "Estimate": result.coef.loc["Conventional", "Coeff"],
        "SE": result.se.loc["Conventional", "Std. Err."],
        "CI Lower": result.ci.loc["Robust", "CI Lower"],
        "CI Upper": result.ci.loc["Robust", "CI Upper"],
        "P-value": result.pv.loc["Robust", "P>|z|"],
    }


def bandwidth_sensitivity(data, rd):
    h_opt = float(rd.bws.loc["h", "left"])
    b_opt = float(rd.bws.loc["b", "left"])
    rows = []
    for h in [h_opt / 2, h_opt, h_opt * 2]:
        result = run_rd(data, h=h, b=b_opt * (h / h_opt))
        rows.append({"Bandwidth": h, **rd_summary(result), "N": sum(result.N_h)})
    table = pd.DataFrame(rows)
    baseline = table.loc[table["Bandwidth"] == h_opt, "Estimate"].iloc[0]
    table["Difference"] = table["Estimate"] - baseline
    table["Percentage Change (%)"] = table["Difference"] / baseline * 100
    return table


def covariate_continuity(data, h, b, covariates=("RES_AREA", "YEAR_BUILT")):
    rows = []
    for var in covariates:
        result = run_rd(data, outcome=var, h=h, b=b)
        rows.append({"Variable": var, **rd_summary(result)})
    return pd.DataFrame(rows)


def housing_size_model(data, h):
    sensitivity_data = data[data["running_variable"].abs() < h].copy()
    sensitivity_data["weight"] = (1 - sensitivity_data["running_variable"].abs() / h).clip(lower=0)
    model = smf.wls("TOTAL_VAL ~ treated * running_variable + RES_AREA", data=sensitivity_data,
                    weights=sensitivity_data["weight"]).fit(cov_type="cluster",
                    cov_kwds={"groups": sensitivity_data["boundary_id"]})
    return model


def make_results(rd_data, rd, benchmark_bias):
    h_opt = float(rd.bws.loc["h", "left"])
    naive_data = local_sample(rd_data, h_opt)
    return {
        "question": "Should homebuyers pay more for homes in higher-scoring school districts in Massachusetts?",
        "design": "Geographic RD",
        "estimand": "Local effect at school district boundaries",
        "estimate": float(rd.coef.loc["Conventional", "Coeff"]),
        "se": float(rd.se.loc["Conventional", "Std. Err."]),
        "ci_lower": float(rd.ci.loc["Robust", "CI Lower"]),
        "ci_upper": float(rd.ci.loc["Robust", "CI Upper"]),
        "n": int(sum(rd.N_h)),
        "unit": "USD per property",
        "baseline": float(naive_data.loc[naive_data["treated"] == 0, "TOTAL_VAL"].mean()),
        "housing_size_benchmark": float(benchmark_bias),
        "reference_property_value": 1000000,
        "decision_threshold": 0.05,
        "bandwidth": h_opt,
    }


def write_results(results, output="results.json"):
    with open(output, "w") as f:
        json.dump(results, f, indent=1, allow_nan=False)
    print(json.dumps(results, indent=1, allow_nan=False))




def load_towns(data_dir):
    data_dir = Path(data_dir)
    with zipfile.ZipFile(data_dir / "towns.zip") as z:
        z.extractall(data_dir / "towns")
    town_path = next((data_dir / "towns").rglob("TOWNSSURVEY_POLYM.shp"))
    return pyogrio.read_dataframe(town_path)


def clean_towns(towns, crs):
    # Clean municipal boundaries

    towns_clean = towns[
        ["TOWN_ID", "TOWN", "geometry"]
    ].copy()

    towns_clean = towns_clean.to_crs(crs)

    towns_clean = towns_clean[
        towns_clean.geometry.notna()
        & ~towns_clean.geometry.is_empty
        & towns_clean.geometry.is_valid
    ].copy()
    return towns_clean


def build_placebo_sample(placebo_housing, towns_clean, bandwidth=1500):
    town_geometry = towns_clean.dissolve(
        by="TOWN_ID"
    ).geometry

    placebo_samples = []

    for district_id, group in placebo_housing.groupby("ORG8CODE"):

        town_ids = sorted(group["TOWN_ID"].unique())

        for town_a, town_b in combinations(town_ids, 2):

            boundary = town_geometry.loc[town_a].boundary.intersection(
                town_geometry.loc[town_b].boundary
            )

            if boundary.geom_type == "GeometryCollection":
                boundary = unary_union([
                    g for g in boundary.geoms
                    if g.geom_type in ["LineString", "MultiLineString"]
                ])

            if boundary.length == 0:
                continue

            sample = group[
                group["TOWN_ID"].isin([town_a, town_b])
            ].copy()

            sample["distance"] = sample.geometry.distance(boundary)

            sample = sample[
                sample["distance"] <= bandwidth
            ].copy()

            sample["placebo_treated"] = (
                sample["TOWN_ID"] == town_b
            ).astype(int)

            sample["placebo_boundary_id"] = (
                f"{district_id}_{town_a}_{town_b}"
            )

            placebo_samples.append(sample)

    placebo_data = pd.concat(
        placebo_samples, ignore_index=True
    )

    placebo_data = placebo_data.sort_values(
        ["distance", "placebo_boundary_id"]
    ).drop_duplicates("_housing_row")

    placebo_data = placebo_data.groupby(
        "placebo_boundary_id"
    ).filter(
        lambda x: x["placebo_treated"].nunique() == 2
    )

    placebo_data["placebo_running_variable"] = np.where(
        placebo_data["placebo_treated"] == 1,
        placebo_data["distance"],
        -placebo_data["distance"]
    )
    return placebo_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="results.json")
    args = parser.parse_args()
    df, schools_clean, school_scores = prepare_geographic_data(*load_inputs(args.data_dir))
    rd_data, _ = build_rd_sample(df, schools_clean, school_scores, bandwidth=1500)
    print("RD candidate observations:", len(rd_data))
    print("School district boundaries:", rd_data["boundary_id"].nunique())
    rd = run_rd(rd_data)
    h_opt = rd.bws.loc["h", "left"]
    b_opt = rd.bws.loc["b", "left"]
    covariate_results = covariate_continuity(rd_data, h_opt, b_opt)
    housing_size_gap = covariate_results.loc[
        covariate_results["Variable"] == "RES_AREA", "Estimate"].iloc[0]
    size_model = housing_size_model(rd_data, h_opt)
    benchmark_bias = size_model.params["RES_AREA"] * housing_size_gap
    write_results(make_results(rd_data, rd, benchmark_bias), args.output)


if __name__ == "__main__":
    main()

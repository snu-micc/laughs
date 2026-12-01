from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .laughs_encoder import LaughsEncoder


def show_detail(results: list[dict], errors: list[dict], show_failures: int = 5) -> None:
    failures = [result for result in results if not result["match"]]

    print(f"\nFailure Examples (showing {min(show_failures, len(failures))}/{len(failures)}):")
    print("-" * 70)
    for result in failures[:show_failures]:
        print(f"[{result['num']}] {result['smiles']}")
        print(f"  Expected: {result['laughs_true']}")
        print(f"  Got:      {result['laughs_pred']}")
        print()

    print(f"Error Examples (showing {min(show_failures, len(errors))}/{len(errors)}):")
    print("-" * 70)
    for error in errors[:show_failures]:
        print(f"[{error['num']}] {error['smiles']}")
        print(f"  Error: {error['error']}")
        print()


def validate_encoder(
    input_path,
    output_dir="data",
    show_failures: int = 5,
    verbose: bool = False,
    mode: str = "stereo",
) -> dict:
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    df = pd.read_csv(input_path)
    df = df.sort_values(by="LAUGHS", key=lambda column: column.isna(), kind="stable").reset_index(drop=True)

    print(f"Loaded {len(df)} samples from {input_path}\n")

    encoder = LaughsEncoder(mode=mode)
    results: list[dict] = []
    errors: list[dict] = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Validating"):
        smiles = row["SMILES"]
        laughs_true = row["LAUGHS"]
        try:
            laughs_pred = encoder.to_laughs(smiles)
            results.append(
                {
                    "num": row["num"],
                    "smiles": smiles,
                    "laughs_true": laughs_true,
                    "laughs_pred": laughs_pred,
                    "match": laughs_pred == laughs_true,
                }
            )
        except Exception as exc:
            errors.append(
                {
                    "num": row["num"],
                    "smiles": smiles,
                    "laughs_true": laughs_true,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    match_count = sum(1 for result in results if result["match"])
    fail_count = sum(1 for result in results if not result["match"])
    error_count = len(errors)
    total = len(df)

    print("\n*** ENCODER VALIDATION RESULTS ***")
    print(f"Total:  {total:>6}")
    print(f"Match:  {match_count:>6} ({match_count / total * 100:>5.1f}%)")
    print(f"Fail:   {fail_count:>6} ({fail_count / total * 100:>5.1f}%)")
    print(f"Error:  {error_count:>6} ({error_count / total * 100:>5.1f}%)")

    if verbose:
        show_detail(results, errors, show_failures)

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "eval_results.csv"
    report_path = output_dir / "eval_results.txt"

    pd.DataFrame(results).to_csv(results_path, index=False)
    with report_path.open("w", encoding="utf-8") as handle:
        for result in results:
            if not result["match"]:
                handle.write(f"{result['num']}, N, {result['smiles']}\n")
                handle.write(f"{result['laughs_true']}\n")
                handle.write(f"{result['laughs_pred']}\n\n")

    print(f"\nReport saved to {results_path} and {report_path}")

    errors_path = None
    if errors:
        errors_path = output_dir / "eval_errors.csv"
        pd.DataFrame(errors).to_csv(errors_path, index=False)
        print(f"Errors saved to {errors_path}")

    return {
        "results": results,
        "errors": errors,
        "results_path": results_path,
        "report_path": report_path,
        "errors_path": errors_path,
        "summary": {
            "total": total,
            "match": match_count,
            "fail": fail_count,
            "error": error_count,
        },
    }

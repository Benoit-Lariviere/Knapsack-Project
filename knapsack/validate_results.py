import csv
import math
from pathlib import Path
from collections import Counter

from . import experiments, solvers


RESULTS_DIR = Path("results")
EXPERIMENTS = ["e1", "e2", "e3", "e4", "e5"]
BENCHMARKS = ["runtime", "memory"]
SEEDS = 20


def load_results(benchmark, experiment):
    path = RESULTS_DIR / benchmark / f"{experiment}.csv"

    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def validate_executions(rows, experiment):
    instances = experiments.instances(
        experiment.upper(), seeds=SEEDS
    )

    algorithms = list(solvers.ALL)

    # Brute force was excluded from E2.
    if experiment == "e2":
        algorithms.remove("brute_force")

    # Generate all expected workload-algorithm combinations.
    expected = {
        (inst.name, algorithm)
        for inst in instances
        for algorithm in algorithms
    }

    # Count the combinations recorded in the CSV.
    actual = Counter(
        (row["instance"], row["algorithm"])
        for row in rows
    )

    # Identify missing and unexpected executions.
    missing = expected - set(actual)
    unexpected = set(actual) - expected

    # Identify executions recorded more than once.
    duplicates = {
        key: count
        for key, count in actual.items()
        if count > 1
    }

    # Verify the number of records.
    count_valid = len(rows) == len(expected)

    print(f"  Expected records: {len(expected)}")
    print(f"  Actual records: {len(rows)}")
    print(f"  Missing executions: {len(missing)}")
    print(f"  Unexpected executions: {len(unexpected)}")
    print(f"  Duplicate executions: {len(duplicates)}")

    return count_valid and not (
        missing or unexpected or duplicates
    )

def validate_workloads(rows, experiment):
        instances = experiments.instances(
            experiment.upper(), seeds=SEEDS
        )

        expected = {
            inst.name: inst
            for inst in instances
        }

        errors = 0

        for row in rows:
            inst = expected.get(row["instance"])

            if inst is None:
                errors += 1
                continue

            if (
                int(row["n"]) != inst.n
                or int(row["C"]) != inst.C
                or int(row["R"]) != inst.R
                or int(row["seed"]) != inst.seed
            ):
                errors += 1
                print(f"  Workload mismatch: {inst.name}")

        print(f"  Workload configuration errors: {errors}")

        return errors == 0

def validate_optimal_values(rows):
        optimal_values = {}

        for row in rows:
            if (
                row["algorithm"] in solvers.EXACT
                and row["status"] == "ok"
                and row["optimal"] == "True"
            ):
                instance = row["instance"]
                value = int(row["value"])

                if instance not in optimal_values:
                    optimal_values[instance] = set()

                optimal_values[instance].add(value)

        errors = 0

        for instance, values in optimal_values.items():
            if len(values) > 1:
                errors += 1
                print(f"  Optimal value disagreement: {instance}")

        print(f"  Optimal value disagreements: {errors}")

        return errors == 0

def validate_solution_quality(rows):
    errors = 0

    for row in rows:
        if not row["value"]:
            continue

        value = int(row["value"])

        if value < 0:
            errors += 1
            print(f"  Negative solution value: {row['instance']}")

        if not row["reference"]:
            continue

        reference = float(row["reference"])

        if value > reference + 0.0001:
            errors += 1
            print(f"  Reference exceeded: {row['instance']}")

        if reference > 0:
            expected_ratio = round(value / reference, 6)

            if not row["ratio_to_ref"]:
                errors += 1
                continue

            actual_ratio = float(row["ratio_to_ref"])

            if abs(expected_ratio - actual_ratio) > 0.000001:
                errors += 1
                print(f"  Incorrect ratio: {row['instance']}")

    print(f"  Solution quality errors: {errors}")

    return errors == 0

def validate_measurements(rows, benchmark):
    errors = 0

    for row in rows:
        runtime = float(row["runtime_s"])

        if not math.isfinite(runtime) or runtime < 0:
            errors += 1
            print(f"  Invalid runtime: {row['instance']}")

        if benchmark == "memory":
            if not row["peak_mem_kb"]:
                errors += 1
                print(f"  Missing memory: {row['instance']}")

            else:
                memory = float(row["peak_mem_kb"])

                if not math.isfinite(memory) or memory < 0:
                    errors += 1
                    print(f"  Invalid memory: {row['instance']}")

        elif row["peak_mem_kb"]:
            errors += 1
            print(f"  Unexpected memory measurement: {row['instance']}")

    print(f"  Measurement errors: {errors}")

    return errors == 0

def validate_statuses(rows):
    valid_statuses = {
        "ok",
        "timeout",
        "out_of_memory",
        "skipped"
    }

    errors = 0

    for row in rows:
        status = row["status"]
        algorithm = row["algorithm"]

        if status not in valid_statuses:
            errors += 1

        if status in {"out_of_memory", "skipped"}:
            if row["value"] or row["optimal"]:
                errors += 1

            if not row["error_message"]:
                errors += 1

        if status == "timeout":
            if row["optimal"] != "False":
                errors += 1

        if status == "ok":
            if not row["value"]:
                errors += 1

            if algorithm in solvers.EXACT:
                if row["optimal"] != "True":
                    errors += 1

    print(f"  Status errors: {errors}")

    counts = Counter(row["status"] for row in rows)

    for status, count in sorted(counts.items()):
        print(f"    {status}: {count}")

    return errors == 0

def validate_cross_benchmark(experiment):
    runtime_rows = load_results("runtime", experiment)
    memory_rows = load_results("memory", experiment)

    optimal_values = {}

    for row in runtime_rows + memory_rows:
        if (
            row["algorithm"] in solvers.EXACT
            and row["status"] == "ok"
            and row["optimal"] == "True"
        ):
            instance = row["instance"]
            value = int(row["value"])

            if instance not in optimal_values:
                optimal_values[instance] = set()

            optimal_values[instance].add(value)

    errors = sum(
        len(values) > 1
        for values in optimal_values.values()
    )

    print(f"  {experiment}: {errors} disagreements")

    return errors == 0

def main():
    passed_count = 0
    total_files = 0
    total_records = 0

    for benchmark in BENCHMARKS:
        for experiment in EXPERIMENTS:
            total_files += 1

            print(f"\n{benchmark}/{experiment}")

            try:
                rows = load_results(benchmark, experiment)
            except FileNotFoundError:
                print("  Validation: FAILED - File not found")
                continue

            total_records += len(rows)

            executions_valid = validate_executions(
                rows, experiment
            )
            workloads_valid = validate_workloads(
                rows, experiment
            )
            optimal_valid = validate_optimal_values(rows)
            quality_valid = validate_solution_quality(rows)
            measurements_valid = validate_measurements(
                rows, benchmark
            )
            statuses_valid = validate_statuses(rows)

            passed = (
                executions_valid
                and workloads_valid
                and optimal_valid
                and quality_valid
                and measurements_valid
                and statuses_valid
            )

            if passed:
                passed_count += 1
                print("  Validation: PASSED")
            else:
                print("  Validation: FAILED")

    print("\nCROSS-BENCHMARK VALIDATION")

    cross_results = [
        validate_cross_benchmark(experiment)
        for experiment in EXPERIMENTS
    ]

    cross_valid = all(cross_results)

    print("\n" + "=" * 40)
    print("VALIDATION SUMMARY")
    print("=" * 40)

    print(f"Total files: {total_files}")
    print(f"Total records: {total_records}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {total_files - passed_count}")
    print(f"Cross-benchmark agreement: {cross_valid}")

    if passed_count == total_files and cross_valid:
        print("\nAll validation checks passed!")
    else:
        print("\nSome validation checks failed.")
    passed_count = 0
    total_files = 0
    total_records = 0

    for benchmark in BENCHMARKS:
        for experiment in EXPERIMENTS:
            total_files += 1

            print(f"\n{benchmark}/{experiment}")

            try:
                rows = load_results(benchmark, experiment)
            except FileNotFoundError:
                print("  Validation: FAILED - File not found")
                continue

            total_records += len(rows)

            executions_valid = validate_executions(rows, experiment)
            workloads_valid = validate_workloads(rows, experiment)
            optimal_valid = validate_optimal_values(rows)
            quality_valid = validate_solution_quality(rows)
            measurements_valid = validate_measurements(rows, benchmark)

            passed = (
                executions_valid
                and workloads_valid
                and optimal_valid
                and quality_valid
                and measurements_valid
            )

            if passed:
                passed_count += 1
                print("  Validation: PASSED")
            else:
                print("  Validation: FAILED")

    print("\n" + "=" * 40)
    print("VALIDATION SUMMARY")
    print("=" * 40)

    print(f"Total files: {total_files}")
    print(f"Total records: {total_records}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {total_files - passed_count}")

    if passed_count == total_files:
        print("\nAll execution checks passed!")
    else:
        print("\nSome execution checks failed.")


if __name__ == "__main__":
    main()
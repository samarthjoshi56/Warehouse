from research_lab.benchmark import paired_primary_tests


def test_paired_primary_tests_apply_wilcoxon_and_bonferroni_per_scenario():
    rows = []
    for seed in range(8):
        rows.extend([
            {
                "scenario": "B",
                "seed": seed,
                "policy": "Improved Greedy",
                "reshuffles": 10,
            },
            {
                "scenario": "B",
                "seed": seed,
                "policy": "Better Policy",
                "reshuffles": 9,
            },
            {
                "scenario": "B",
                "seed": seed,
                "policy": "Equal Policy",
                "reshuffles": 10,
            },
            {
                "scenario": "B",
                "seed": seed,
                "policy": "Worse Policy",
                "reshuffles": 11,
            },
        ])

    results = {
        row["policy"]: row
        for row in paired_primary_tests(rows)
    }

    assert results["Better Policy"]["paired_episodes"] == 8
    assert results["Better Policy"]["test"] == "two-sided Wilcoxon signed-rank"
    assert results["Better Policy"]["bonferroni_p_value"] < 0.05
    assert results["Better Policy"]["significant_0_05"] is True
    assert results["Equal Policy"]["p_value"] == 1.0
    assert results["Equal Policy"]["significant_0_05"] is False
    assert results["Worse Policy"]["mean_difference"] == 1.0

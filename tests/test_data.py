from tools.reproduce import get_results


def test_recorded_study():
    rows = get_results()
    pt = next(r for r in rows if (r["v"], r["k"], r["task"]) == (2, 64, "F"))
    assert round(pt["native_over_mixed3"], 3) == 1.359
    assert round(pt["serial_over_mixed3"], 3) == 1.052
    assert round(pt["serial_same_cut_over_tree"], 3) == 0.989
    assert round(pt["mixed3_time_reduction_pct"], 1) == 26.4


def test_readme_boundaries():
    rows = get_results()
    pt = next(r for r in rows if (r["v"], r["k"], r["task"]) == (2, 64, "F"))
    assert [round(pt[x + "_us"], 3) for x in ("native", "serial", "tree", "mixed3")] == [
        197.984,
        153.216,
        154.976,
        145.696,
    ]
    assert round(pt["native_over_tree"], 3) == 1.278
    assert round(pt["native_us"] / pt["serial_us"], 3) == 1.292
    pt = next(r for r in rows if (r["v"], r["k"], r["task"]) == (8, 16, "F"))
    assert round(pt["native_over_mixed3"], 3) == 0.935


def test_ptx_labels():
    import pytest
    from tools.compare_ptx import compare

    body = ".visible .entry test() {\n$L__BB27_1:\n  bra $L__BB27_1;\n}\n"
    assert compare(body, body.replace("27", "0")) == 1
    with pytest.raises(ValueError, match="Different"):
        compare(body, body.replace("_1;", "_2;"))

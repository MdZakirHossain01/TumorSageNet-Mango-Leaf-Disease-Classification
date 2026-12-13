from tumorsagenet.evaluation.ablation import ablation_plan, smoke_overrides
from tumorsagenet.evaluation.audit import (
    accuracy_from_matrix,
    attainable_counts,
    load_claims,
    load_published,
    rounds_to,
    run_audit,
    table_from_binary_counts,
    truncates_to,
)


def test_fig11_reproduces_tables_3_and_4_exactly():
    reg, details = run_audit()
    for key in ("knn_k3", "knn_k10"):
        assert details[key]["cells_matching"] == details[key]["cells_compared"] == 48
    assert details["knn_k3"]["sum_tp"] == 652 and details["knn_k10"]["sum_tp"] == 584
    assert set(reg.columns) >= {"id", "finding", "severity", "status"}
    assert reg.id.is_unique


def test_samples_average_is_sum_tp_over_n():
    pub = load_published()
    t = table_from_binary_counts(pub["fig11_binary_confusion"]["k3"], pub["class_order"])
    row = t.set_index("class").loc["Samples Avg"]
    assert abs(row.recall - 652 / 800) < 1e-12


def test_custom_cnn_matrix_is_318_of_320():
    pub = load_published()
    a = accuracy_from_matrix(pub["fig12_multiclass_confusion"]["custom_cnn_w"]["matrix"])
    assert (a["correct"], a["total"]) == (318, 320)
    assert a["row_sums"] == list(pub["table6_hybrid"]["supports"].values())


def test_attainability():
    assert not attainable_counts(99.87, 2, 320)["attainable_by_rounding"]
    assert not attainable_counts(99.87, 2, 80)["attainable_by_rounding"]
    assert attainable_counts(99.87, 2, 800)["rounded"] == [799]
    assert attainable_counts(97.5, 1, 80)["rounded"] == [78]
    assert rounds_to(0.815, 0.81, 2) and rounds_to(0.8149, 0.81, 2)
    assert truncates_to(0.99875, 0.9987, 4)


def test_claims_file_has_required_fields():
    c = load_claims()
    assert list(c.columns) == ["source_page", "source_item", "model", "metric", "value", "unit",
                               "cohort", "notes"]
    assert len(c) > 20


def test_ablation_plan_unique_and_smoke_swap():
    plan = ablation_plan()
    assert len({e.ablation_id for e in plan}) == len(plan)
    hyb = [e for e in plan if e.model == "hybrid"][0]
    assert smoke_overrides(hyb).model == "hybrid_smoke"
    import pytest
    with pytest.raises(ValueError):
        ablation_plan(("nope",))


def test_published_reference_tables_cover_every_transcribed_table():
    from tumorsagenet.reporting.tables import published_reference_tables

    tables = published_reference_tables(load_published())
    assert set(tables) == {"table3", "table4", "table5", "table6", "table8", "table9", "table10"}
    assert all((df.provenance == "PUBLISHED_REFERENCE").all() for df in tables.values())
    assert tables["table6"].support.sum() == 320
    assert set(tables["table10"].model) == {"alexnet", "vgg16", "vgg19", "efficientnet_b7"}


def test_table10_learning_rate_survives_latex_rounding(tmp_path):
    from tumorsagenet.reporting.tables import published_reference_tables, write_table

    df = published_reference_tables(load_published())["table10"]
    tex = write_table(df, tmp_path, "t10", "cap", "tab:t10", digits=2)["tex"].read_text(encoding="utf-8")
    assert "0.001" in tex and " 0.00 " not in tex

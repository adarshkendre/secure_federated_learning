"""Local read-only Streamlit viewer. Launch from the project root."""

import csv
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from fededge.artifacts import DisplayRun, discover, read_statistics

COLORS = ["#117b77", "#4266ce", "#cf653c", "#8864ba", "#dba333", "#469fc0"]


def chart(fig, title: str, key: str) -> None:
    fig.update_layout(
        title=dict(text=title, font_size=17),
        height=310,
        margin=dict(l=10, r=14, t=50, b=12),
        legend=dict(orientation="h", y=-0.25, title_text=""),
        hovermode="x unified",
    )
    st.plotly_chart(fig, key=key, width="stretch", config={"displaylogo": False})


def pct(value: float | None) -> str:
    return f"{value:.2%}" if value is not None else "—"


def study_view(runs: dict[str, DisplayRun]) -> None:
    studies = sorted(
        {
            str(Path(n).parent)
            for n, r in runs.items()
            if r.overview["dataset"] == "fashion_mnist"
            and (Path("runs") / Path(n).parent / "comparison.csv").is_file()
        }
    )
    if not studies:
        return
    st.subheader("Benchmark results")
    study = st.selectbox("Study folder", studies)
    records = []
    for name, r in runs.items():
        if str(Path(name).parent) != study or r.overview["dataset"] != "fashion_mnist":
            continue
        o = r.overview
        partition = (
            "IID" if o["partition"] == "iid" else f"α = {r.settings.get('alpha')}"
        )
        update = (
            "dense" if r.settings.get("k") == r.settings.get("dimension") else "sparse"
        )
        records.append(
            dict(
                partition=partition,
                method=f"{o['scheduler']} · {update}",
                accuracy=o.get("test_accuracy", float("nan")),
                applied=o["applied"],
                aborted=o["aborted"],
                uplink_bytes=o.get("uplink_bytes"),
                energy_j=o.get("energy_j"),
                latency_s=o.get("latency_s"),
            )
        )
    table = (
        pd.DataFrame(records)
        .groupby(["partition", "method"], as_index=False)
        .agg(
            runs=("applied", "size"),
            evaluated=("accuracy", "count"),
            test_mean=("accuracy", "mean"),
            test_sd=("accuracy", "std"),
            aborted_mean=("aborted", "mean"),
            uplink_bytes_mean=("uplink_bytes", "mean"),
            energy_j_mean=("energy_j", "mean"),
            latency_s_mean=("latency_s", "mean"),
        )
    )
    st.caption(
        "Means across runs in the study folder. Error bars show one sample standard deviation. Runs without test scores are counted separately."
    )
    if table["evaluated"].sum():
        fig = px.bar(
            table,
            x="partition",
            y="test_mean",
            error_y="test_sd" if table["test_sd"].notna().any() else None,
            color="method",
            barmode="group",
            color_discrete_sequence=COLORS,
            labels={"partition": "Partition", "test_mean": "Test accuracy"},
        )
        fig.update_yaxes(tickformat=".0%")
        chart(fig, "Final test accuracy by method", "benchmark")
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button(
        "Export benchmark means",
        table.to_csv(index=False),
        "fededge-benchmark.csv",
        "text/csv",
    )


def paired_view(current: str) -> None:
    path = Path("runs") / Path(current).parent / "ablation.csv"
    if not path.is_file():
        return
    try:
        rows = read_statistics(path)
    except (csv.Error, ValueError, OSError, KeyError, TypeError, OverflowError):
        st.warning("Unable to validate paired statistics for this study.")
        return
    if not rows:
        return
    st.subheader("Paired ablations")
    table = pd.DataFrame(rows)
    metric = st.selectbox("Study metric", table.metric.unique())
    selected = table[table.metric == metric]
    st.caption(
        "Differences are arm minus reference within seed. Error bars show one sample standard deviation. Accuracy is a fraction. Traffic, latency and energy are modeled."
    )
    if "paired_mean" in selected and selected.pairs.sum():
        fig = px.bar(
            selected,
            x="paired_mean",
            y="arm",
            orientation="h",
            error_x="paired_sd" if "paired_sd" in selected else None,
            color_discrete_sequence=COLORS,
        )
        chart(fig, "Paired difference from reference", "paired")
    st.dataframe(selected, width="stretch", hide_index=True)
    st.download_button(
        "Export study statistics",
        table.to_csv(index=False),
        "fededge-paired.csv",
        "text/csv",
    )


def main() -> None:
    st.set_page_config(page_title="FedEdge-PR • Experiments", layout="wide")
    runs, skipped = discover(Path("runs"))
    with st.sidebar:
        st.header("FedEdge-PR")
        st.caption("FEDERATED LEARNING  /  RUN EXPLORER")
        st.button("Refresh artifacts", width="stretch")
        if skipped:
            st.caption(f"Skipped {skipped} incomplete or incompatible runs.")
    if not runs:
        st.title("Experiment explorer")
        st.info(
            "No completed artifact sets found under runs/. Run a local experiment first."
        )
        st.code(
            "python -m fededge.cli run --config configs/smoke.yaml --output runs/demo"
        )
        return
    with st.sidebar:
        datasets = sorted({r.overview["dataset"] for r in runs.values()})
        dataset = st.selectbox("Dataset", datasets)
        names = [n for n, r in runs.items() if r.overview["dataset"] == dataset]
        current = st.selectbox("Primary run", names)
        others = st.multiselect("Compare with", [n for n in names if n != current])
        st.divider()
        st.caption("Local CPU simulation • Read only")
        st.caption("No encryption or formal DP. Network and energy values are modeled.")
    selected = [current, *others]
    run = runs[current]
    o = run.overview
    st.title(
        {
            "fashion_mnist": "Fashion-MNIST",
            "femnist": "FEMNIST",
            "cifar10": "CIFAR-10",
            "synthetic": "Synthetic classification",
        }[dataset]
    )
    st.caption(
        f"{current}  ·  {o['model'].upper()}  /  {o['partition']}  /  {o['scheduler']}  /  {o['backend']}  /  {o['encoding']}  ·  {o['status']}"
    )
    if o["status"] != "completed":
        st.warning(
            "This run stopped early or has no applied rounds. Check the attempt log."
        )
    cards = st.columns(5)
    cards[0].metric(
        "Test accuracy" if dataset != "synthetic" else "Public accuracy",
        pct(o.get("test_accuracy" if dataset != "synthetic" else "accuracy")),
    )
    cards[1].metric("Applied / attempted", f"{o['applied']} / {o['attempted']}")
    cards[2].metric("Released", o["released"])
    cards[3].metric("Aborted", o["aborted"])
    cards[4].metric("Host runtime", f"{o['elapsed_s']:.2f} s")
    st.caption(
        "Simulation only  ·  No cryptographic confidentiality or validated privacy guarantee"
    )
    frame = pd.DataFrame(
        [dict(run=n, **row) for n in selected for row in runs[n].rounds]
    )
    primary = pd.DataFrame(run.rounds)
    summary = pd.DataFrame(
        [dict(run=n, **runs[n].overview, **runs[n].settings) for n in selected]
    )
    learning, resources, protocol, comparison = st.tabs(
        ["Learning", "Resources", "Round log", "Compare & export"]
    )
    with learning:
        axis = st.radio(
            "Horizontal axis", ["Attempt", "Cumulative host seconds"], horizontal=True
        )
        x = "attempt" if axis == "Attempt" else "cumulative_s"
        if "accuracy" in frame:
            left, right = st.columns(2)
            for panel, field, title in [
                (
                    left,
                    "accuracy",
                    "Validation accuracy"
                    if dataset != "synthetic"
                    else "Public accuracy",
                ),
                (right, "loss", "Cross-entropy loss"),
            ]:
                with panel:
                    fig = px.line(
                        frame.dropna(subset=[field]),
                        x=x,
                        y=field,
                        color="run",
                        markers=True,
                        color_discrete_sequence=COLORS,
                        labels={x: axis, field: title},
                    )
                    if field == "accuracy":
                        fig.update_yaxes(tickformat=".0%", range=[0, 1])
                    chart(fig, title, field)
            st.caption(
                "Curves show evaluated updates only. Cumulative time sums recorded attempts, including aborts."
            )
        else:
            st.info("No public evaluation available.")
        if "target_accuracy" in run.settings:
            hit = run.settings.get("target_attempt")
            st.write(
                f"Validation target {pct(run.settings['target_accuracy'])} • "
                + (f"First reached on attempt {hit}" if hit else "Not reached")
            )
        with st.expander("Public experiment settings"):
            st.json(run.settings)
    with resources:
        if "energy_j" in primary:
            a, b, c = st.columns(3)
            a.metric("Modeled latency", f"{o['latency_s']:.2f} s")
            b.metric("Modeled energy", f"{o['energy_j']:.2f} J")
            c.metric("Inclusion coverage", pct(o.get("inclusion_coverage")))
            left, right = st.columns(2)
            with left:
                chart(
                    px.bar(
                        primary,
                        x="attempt",
                        y=["uplink_bytes", "downlink_bytes"],
                        color_discrete_sequence=COLORS,
                        labels={"value": "Bytes"},
                    ),
                    "Modeled payload traffic",
                    "traffic",
                )
                chart(
                    px.bar(
                        primary,
                        x="attempt",
                        y=["control_up_bytes", "control_down_bytes"],
                        color_discrete_sequence=COLORS,
                        labels={"value": "Bytes"},
                    ),
                    "Modeled control traffic",
                    "control",
                )
            with right:
                metric = st.selectbox("Per-attempt cost", ["energy_j", "latency_s"])
                chart(
                    px.line(
                        primary,
                        x="attempt",
                        y=metric,
                        markers=True,
                        color_discrete_sequence=COLORS,
                    ),
                    "Modeled "
                    + ("energy (J)" if metric == "energy_j" else "latency (s)"),
                    "cost",
                )
                if run.participation:
                    fig = px.bar(
                        pd.DataFrame(run.participation),
                        x="device",
                        y=["selection_rate", "inclusion_rate"],
                        barmode="group",
                        color_discrete_sequence=COLORS,
                    )
                    fig.update_yaxes(tickformat=".0%")
                    chart(fig, "Participation by device class", "participation")
        else:
            st.info("Resource modeling unavailable for this run.")
    with protocol:
        if "accepted" in primary and "recovery_responders" in primary:
            left, right = st.columns(2)
            with left:
                chart(
                    px.bar(
                        primary,
                        x="attempt",
                        y=["invited", "accepted", "recovery_responders"],
                        barmode="group",
                        color_discrete_sequence=COLORS,
                    ),
                    "Contributors and responders",
                    "participants",
                )
            with right:
                chart(
                    px.bar(
                        primary,
                        x="attempt",
                        y=["early_dropouts", "upload_dropouts", "recovery_dropouts"],
                        color_discrete_sequence=COLORS,
                    ),
                    "Dropouts by phase",
                    "dropout",
                )
        if "coordinate_coverage" in primary:
            chart(
                px.line(
                    primary,
                    x="attempt",
                    y=["fraction", "coordinate_coverage"],
                    markers=True,
                    color_discrete_sequence=COLORS,
                ),
                "Selected fraction and released coverage",
                "compression",
            )
            chart(
                px.line(
                    primary,
                    x="attempt",
                    y="clip_radius",
                    markers=True,
                    color_discrete_sequence=COLORS,
                ),
                "Clipping radius",
                "clip",
            )
        if "illustrative_epsilon" in primary:
            st.warning(
                "Illustrative continuous aggregate ledger only. Individual uploads are visible. No DP guarantee."
            )
            chart(
                px.line(
                    primary,
                    x="attempt",
                    y="illustrative_epsilon",
                    markers=True,
                    color_discrete_sequence=COLORS,
                ),
                "Conditional illustration only",
                "ledger",
            )
        st.dataframe(primary, width="stretch", hide_index=True)
    with comparison:
        paired_view(current)
        if dataset == "fashion_mnist":
            study_view(runs)
        st.subheader("Selected runs")
        st.caption(
            "Select comparison runs in the sidebar. Check training sizes, partition, thresholds and weighting before drawing conclusions."
        )
        st.dataframe(summary, width="stretch", hide_index=True)
        if len(selected) > 1 and "test_accuracy" in summary:
            chart(
                px.bar(
                    summary,
                    x="test_accuracy",
                    y="run",
                    orientation="h",
                    color="partition",
                    color_discrete_sequence=COLORS,
                ),
                "Final test accuracy",
                "test",
            )
        st.download_button(
            "Export selected summaries",
            summary.to_csv(index=False),
            "fededge-summary.csv",
            "text/csv",
        )
        st.download_button(
            "Export selected attempts",
            frame.to_csv(index=False),
            "fededge-rounds.csv",
            "text/csv",
        )


main()

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_pdf_report(
    output_path: Path,
    dataset_meta: Dict[str, Any],
    profile: Optional[Dict[str, Any]],
    quality: Optional[Dict[str, Any]],
    anomaly: Optional[Dict[str, Any]],
    ml_run: Optional[Dict[str, Any]],
    cleaning_ops: List[Dict[str, Any]],
    comparison: Optional[Dict[str, Any]],
) -> Path:
    doc = SimpleDocTemplate(str(output_path), pagesize=letter, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    elements: List[Any] = []

    def add_heading(text: str):
        elements.append(Spacer(1, 10))
        elements.append(Paragraph(f"<b>{text}</b>", styles["Heading2"]))
        elements.append(Spacer(1, 4))

    def add_table(data: List[List[str]], col_widths=None):
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ])
        )
        elements.append(tbl)
        elements.append(Spacer(1, 8))

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    elements.append(Paragraph("<b>DataGuard AI — Analytical Governance & Risk Report</b>", styles["Title"]))
    elements.append(Paragraph(f"Dataset: {dataset_meta.get('name')} ({dataset_meta.get('id')})", styles["Normal"]))
    elements.append(Paragraph(f"Generated: {ts} | Source File: {dataset_meta.get('original_filename')}", styles["Normal"]))

    add_heading("1. Dataset Summary")
    if profile and profile.get("overview"):
        ov = profile["overview"]
        elements.append(Paragraph(profile.get("summary_text", ""), styles["Normal"]))
        add_table([
            ["Metric", "Value", "Metric", "Value"],
            ["Total Rows", str(ov.get("total_rows")), "Total Columns", str(ov.get("total_columns"))],
            ["Numerical Cols", str(ov.get("numerical_count")), "Categorical Cols", str(ov.get("categorical_count"))],
            ["Missing Cells", f"{ov.get('missing_cells')} ({ov.get('missing_pct')}%)", "Duplicate Rows", f"{ov.get('duplicate_rows')} ({ov.get('duplicate_pct')}%)"],
        ])
    else:
        elements.append(Paragraph("Profiling has not been executed yet.", styles["Normal"]))

    add_heading("2. Data Quality Assessment")
    if quality:
        scores = quality.get("scores", {})
        add_table([
            ["Dimension", "Score (0–100)", "Weight"],
            ["Overall Quality Score", str(scores.get("overall_score")), "100%"],
            ["Completeness", str(scores.get("completeness_score")), "30%"],
            ["Uniqueness", str(scores.get("uniqueness_score")), "20%"],
            ["Validity", str(scores.get("validity_score")), "30%"],
            ["Consistency", str(scores.get("consistency_score")), "20%"],
        ])
        issues = quality.get("issues", [])[:15]
        if issues:
            rows = [["Code", "Column", "Category", "Severity", "Affected"]]
            for iss in issues:
                rows.append([
                    str(iss.get("issue_code", "")),
                    str(iss.get("column_name", ""))[:22],
                    str(iss.get("category", ""))[:24],
                    str(iss.get("severity", "")),
                    str(iss.get("affected_count", 0)),
                ])
            add_table(rows)
    else:
        elements.append(Paragraph("Quality check has not been executed yet.", styles["Normal"]))

    add_heading("3. Anomaly Detection Results")
    if anomaly:
        elements.append(Paragraph(
            f"Algorithm: {anomaly.get('algorithm')} (contamination={anomaly.get('contamination')}). "
            f"Detected {anomaly.get('anomaly_count')} unusual records out of {anomaly.get('total_analyzed')} "
            f"({anomaly.get('anomaly_percentage')}%).",
            styles["Normal"],
        ))
        elements.append(Paragraph(anomaly.get("disclaimer", ""), styles["Italic"]))
    else:
        elements.append(Paragraph("Anomaly detection has not been executed yet.", styles["Normal"]))

    add_heading("4. Predictive Risk Modeling & Explainability")
    if ml_run and ml_run.get("models"):
        elements.append(Paragraph(
            f"Target: {ml_run.get('target_column')} | Task: {ml_run.get('task_type')} | "
            f"Best Model ({ml_run.get('selection_metric')}): {ml_run.get('best_model_name')}",
            styles["Normal"],
        ))
        m_rows = [["Model", "Best", "Metrics Summary"]]
        for m in ml_run["models"]:
            met_str = ", ".join(
                f"{k}={v}" for k, v in m.get("metrics", {}).items() if isinstance(v, (int, float))
            )
            m_rows.append([m["model_name"], "Yes" if m.get("is_best") else "No", met_str[:90]])
        add_table(m_rows)
        best_m = next((m for m in ml_run["models"] if m.get("is_best")), ml_run["models"][0])
        fi = best_m.get("feature_importance", [])[:8]
        if fi:
            fi_rows = [["Feature", "Normalized Importance"]]
            for item in fi:
                fi_rows.append([str(item["feature"]), str(item["importance"])])
            add_table(fi_rows)
    else:
        elements.append(Paragraph("Supervised risk models have not been trained yet.", styles["Normal"]))

    add_heading("5. Data Cleaning History & Before/After Comparison")
    if cleaning_ops:
        c_rows = [["Step", "Operation", "Column", "Affected Rows", "Summary"]]
        for op in cleaning_ops[:15]:
            c_rows.append([
                str(op.get("step_order")),
                str(op.get("operation_type")),
                str(op.get("column_name") or "-"),
                str(op.get("affected_rows")),
                str(op.get("new_summary", ""))[:55],
            ])
        add_table(c_rows)
    if comparison:
        elements.append(Paragraph(comparison.get("analytical_summary", ""), styles["Normal"]))

    add_heading("6. Recommendations")
    for rec in (quality or {}).get("recommendations", ["Run quality checks to generate recommendations."]):
        elements.append(Paragraph(f"• {rec}", styles["Normal"]))

    doc.build(elements)
    return output_path


def generate_excel_report(
    output_path: Path,
    dataset_meta: Dict[str, Any],
    profile: Optional[Dict[str, Any]],
    quality: Optional[Dict[str, Any]],
    anomaly: Optional[Dict[str, Any]],
    ml_run: Optional[Dict[str, Any]],
    cleaning_ops: List[Dict[str, Any]],
    comparison: Optional[Dict[str, Any]],
) -> Path:
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df = pd.DataFrame([
            {"Field": "Dataset ID", "Value": dataset_meta.get("id")},
            {"Field": "Dataset Name", "Value": dataset_meta.get("name")},
            {"Field": "Original Filename", "Value": dataset_meta.get("original_filename")},
            {"Field": "Rows (Original)", "Value": dataset_meta.get("row_count")},
            {"Field": "Columns", "Value": dataset_meta.get("col_count")},
            {"Field": "Generated UTC", "Value": datetime.now(timezone.utc).isoformat()},
        ])
        summary_df.to_excel(writer, sheet_name="Summary", index=False)

        if profile and profile.get("column_stats"):
            pd.DataFrame(profile["column_stats"]).to_excel(writer, sheet_name="Column_Profile", index=False)

        if quality and quality.get("issues"):
            pd.DataFrame(quality["issues"]).to_excel(writer, sheet_name="Quality_Issues", index=False)

        if anomaly and anomaly.get("top_anomalies"):
            flat_anom = [
                {
                    "row_index": a["row_index"],
                    "anomaly_score": a["anomaly_score"],
                    "raw_model_score": a["raw_model_score"],
                    "top_contributors": "; ".join(f"{c['column']} (z={c['z_score']})" for c in a["contributing_columns"]),
                }
                for a in anomaly["top_anomalies"]
            ]
            pd.DataFrame(flat_anom).to_excel(writer, sheet_name="Anomalies", index=False)

        if ml_run and ml_run.get("models"):
            ml_rows = []
            for m in ml_run["models"]:
                row = {"model_name": m["model_name"], "is_best": m["is_best"]}
                for k, v in m["metrics"].items():
                    if isinstance(v, (int, float, str)):
                        row[k] = v
                ml_rows.append(row)
            pd.DataFrame(ml_rows).to_excel(writer, sheet_name="Model_Metrics", index=False)

        if cleaning_ops:
            pd.DataFrame(cleaning_ops).to_excel(writer, sheet_name="Cleaning_History", index=False)

        if comparison and comparison.get("quality_comparison"):
            qc = comparison["quality_comparison"]
            pd.DataFrame([
                {"State": "Before Cleaning", **qc["before"]},
                {"State": "After Cleaning", **qc["after"]},
            ]).to_excel(writer, sheet_name="Before_After_Quality", index=False)

    return output_path


def generate_csv_report(
    output_path: Path,
    dataset_meta: Dict[str, Any],
    quality: Optional[Dict[str, Any]],
    ml_run: Optional[Dict[str, Any]],
    comparison: Optional[Dict[str, Any]],
) -> Path:
    rows: List[Dict[str, Any]] = []
    ts = datetime.now(timezone.utc).isoformat()
    rows.append({"section": "metadata", "metric": "dataset_id", "value": dataset_meta.get("id"), "timestamp": ts})
    rows.append({"section": "metadata", "metric": "dataset_name", "value": dataset_meta.get("name"), "timestamp": ts})

    if quality:
        for k, v in quality.get("scores", {}).items():
            rows.append({"section": "quality_score", "metric": k, "value": v, "timestamp": ts})
        for iss in quality.get("issues", []):
            rows.append({
                "section": "quality_issue",
                "metric": f"{iss['issue_code']}:{iss['column_name']}:{iss['category']}",
                "value": f"severity={iss['severity']}; affected={iss['affected_count']}",
                "timestamp": ts,
            })

    if ml_run:
        for m in ml_run.get("models", []):
            for k, v in m.get("metrics", {}).items():
                if isinstance(v, (int, float)):
                    rows.append({"section": f"ml_{m['model_name']}", "metric": k, "value": v, "timestamp": ts})

    if comparison and comparison.get("quality_comparison"):
        for k, v in comparison["quality_comparison"].get("deltas", {}).items():
            rows.append({"section": "before_after_delta", "metric": k, "value": v, "timestamp": ts})

    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path

"""Render a validated MarketBrief to Markdown."""

from __future__ import annotations

from scout.schemas import MarketBrief


def _format_money(amount: float | None, currency: str, period: str) -> str:
    if amount is None:
        return "N/A"
    if amount >= 1000 and amount.is_integer():
        return f"{currency} {int(amount):,} / {period}"
    return f"{currency} {amount:,.2f} / {period}"


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render a MarketBrief into a structured 5-section Markdown document."""
    lines: list[str] = [
        f"# Talent Market Brief: {brief.recommendations.job_title}",
        "",
        "## Summary",
        brief.summary.strip(),
        "",
        "## Insights",
    ]

    if brief.insights:
        lines.extend(
            [
                "| Dimension | Insight | Confidence | n | Evidence IDs |",
                "|---|---|---|---|---|",
            ]
        )
        for ins in brief.insights:
            safe_stmt = ins.statement.replace("|", "\\|").replace("\n", " ").strip()
            ev = ", ".join(ins.evidence_ids) if ins.evidence_ids else "—"
            lines.append(
                f"| {ins.dimension} | {safe_stmt} | {ins.confidence} | {ins.n_postings} | {ev} |"
            )
    else:
        lines.append("No market insights available.")

    rec = brief.recommendations
    band = rec.salary_band
    if band.min is not None and band.max is not None:
        band_str = (
            f"{_format_money(band.min, band.currency, band.period)} to "
            f"{_format_money(band.max, band.currency, band.period)}"
        )
    else:
        band_str = f"Not disclosed ({band.currency} / {band.period})"

    skills_str = ", ".join(rec.top_skills) if rec.top_skills else "None identified"

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Target job title:** {rec.job_title}",
            f"- **Recommended salary band:** {band_str} ({band.basis})",
            f"- **Top skills to prioritize:** {skills_str}",
        ]
    )

    if brief.competitor_insights or brief.run_notes.competitor_note:
        lines.extend(["", "### Competitor Results in Listings"])
        if brief.competitor_insights:
            lines.extend(
                [
                    "| Competitor | Postings | Roles | Skills | Pay | Note | Evidence IDs |",
                    "|---|---|---|---|---|---|---|",
                ]
            )
            for comp in brief.competitor_insights:
                roles_str = ", ".join(comp.roles) if comp.roles else "—"
                skills_cell = ", ".join(comp.skills) if comp.skills else "—"
                ev_str = ", ".join(comp.evidence_ids) if comp.evidence_ids else "—"
                safe_note = comp.note.replace("|", "\\|").replace("\n", " ").strip() or "—"
                lines.append(
                    f"| {comp.company} | {comp.posting_count} | {roles_str} | {skills_cell} | {comp.pay_summary or 'Pay not disclosed'} | {safe_note} | {ev_str} |"
                )
        else:
            lines.append(brief.run_notes.competitor_note)

    lines.extend(
        [
            "",
            "## Hiring outlook",
            f"- **Rating:** {brief.outlook.rating}",
            f"- **Reason:** {brief.outlook.reason.strip()}",
            "",
            "## Run notes",
            f"- **Postings analysed:** {brief.run_notes.postings_analysed}",
            f"- **Broaden retries used:** {brief.run_notes.retries_used}",
        ]
    )

    if brief.run_notes.questions_asked:
        lines.append("- **Clarifying Q&A:**")
        for q, a in zip(brief.run_notes.questions_asked, brief.run_notes.answers):
            lines.append(f"  - Q: {q} -> A: {a or '(blank)'}")
    else:
        lines.append("- **Clarifying Q&A:** None (request was fully specified)")

    if brief.run_notes.assumptions:
        lines.append("- **Assumptions:**")
        for assumption in brief.run_notes.assumptions:
            lines.append(f"  - {assumption}")

    if brief.run_notes.warnings:
        lines.append("- **Warnings & data quality notes:**")
        for warning in brief.run_notes.warnings:
            lines.append(f"  - {warning}")

    if brief.run_notes.suggested_job_description:
        lines.extend(
            [
                "",
                "### Possible Job Description",
                "```text",
                brief.run_notes.suggested_job_description.strip(),
                "```",
            ]
        )

    lines.append("")
    return "\n".join(lines)

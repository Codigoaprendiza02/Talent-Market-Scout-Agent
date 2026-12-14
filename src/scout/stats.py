"""Pure functions for demand, compensation, skill normalization, and outlook signals."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import re

from scout.config import (
    ANNUAL_HOURS,
    DAYS_PER_YEAR,
    FX_RATES_AS_OF,
    FX_RATES_TO_USD,
    MAX_PLAUSIBLE_ANNUAL_USD,
    MIN_DISCLOSED_SALARIES,
    MIN_PLAUSIBLE_ANNUAL_USD,
    MONTHS_PER_YEAR,
    OUTLIER_TRIM_MIN_SAMPLES,
    OUTLOOK_CONCENTRATED_TOP5_SHARE,
    OUTLOOK_FAVOURABLE_MIN_SCORE,
    OUTLOOK_FRESHNESS_HIGH_PCT,
    OUTLOOK_HARD_TO_FILL_MAX_SCORE,
    OUTLOOK_HIGH_DISPERSION_RATIO,
    OUTLOOK_HIGH_SKILL_STRINGENCY,
    OUTLOOK_HIGH_VOLUME_THRESHOLD,
    OUTLOOK_LOW_VOLUME_THRESHOLD,
    SALARY_TRIM_LOWER_QUANTILE,
    SALARY_TRIM_UPPER_QUANTILE,
    TOP_EMPLOYERS_LIMIT,
    TOP_SKILLS_LIMIT,
    WEEKS_PER_YEAR,
)
from scout.schemas import (
    BatchResult,
    CompStats,
    DemandStats,
    EmployerCount,
    MarketStats,
    OutlookRating,
    OutlookSignals,
    Posting,
    SalaryPeriod,
    SkillStat,
)

_PERIOD_MULTIPLIERS: dict[SalaryPeriod, float] = {
    "annual": 1.0,
    "unknown": 1.0,
    "monthly": float(MONTHS_PER_YEAR),
    "weekly": float(WEEKS_PER_YEAR),
    "daily": float(DAYS_PER_YEAR),
    "hourly": float(ANNUAL_HOURS),
}

SKILL_ALIASES: dict[str, str] = {
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "postgres sql": "postgresql",
    "postgre sql": "postgresql",
    "psql": "postgresql",
    "js": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
    "py": "python",
    "python": "python",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "excel": "excel",
    "powerbi": "power bi",
    "power-bi": "power bi",
    "ms power bi": "power bi",
    "microsoft power bi": "power bi",
    "power bi": "power bi",
    "tableau": "tableau",
    "sql": "sql",
    "structured query language": "sql",
    "t-sql": "sql",
    "pl/sql": "sql",
    "ms sql": "sql server",
    "mssql": "sql server",
    "microsoft sql server": "sql server",
    "sql server": "sql server",
    "mysql": "mysql",
    "nodejs": "node.js",
    "node js": "node.js",
    "node.js": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "react": "react",
    "nextjs": "next.js",
    "next.js": "next.js",
    "k8s": "kubernetes",
    "kubernetes": "kubernetes",
    "gcp": "google cloud",
    "google cloud platform": "google cloud",
    "google cloud": "google cloud",
    "amazon web services": "aws",
    "aws": "aws",
    "azure": "azure",
    "microsoft azure": "azure",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "tf": "tensorflow",
    "tensorflow": "tensorflow",
    "py torch": "pytorch",
    "pytorch": "pytorch",
    "gen ai": "generative ai",
    "genai": "generative ai",
    "generative ai": "generative ai",
    "llms": "llm",
    "large language models": "llm",
    "large language model": "llm",
    "llm": "llm",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
    "ci/cd": "ci/cd",
    "docker": "docker",
    "git": "git",
    "pandas": "pandas",
    "numpy": "numpy",
    "spark": "apache spark",
    "pyspark": "pyspark",
    "snowflake": "snowflake",
    "bigquery": "bigquery",
    "looker": "looker",
    "dbt": "dbt",
    "airflow": "apache airflow",
    "apache airflow": "apache airflow",
    "etl": "etl",
    "elt": "elt",
    "sas": "sas",
    "r": "r",
    "java": "java",
    "scala": "scala",
    "c++": "c++",
    "c#": "c#",
    "go": "go",
    "golang": "go",
    "rust": "rust",
    "databricks": "databricks",
    "azure databricks": "databricks",
    "redshift": "amazon redshift",
    "amazon redshift": "amazon redshift",
    "kafka": "apache kafka",
    "apache kafka": "apache kafka",
    "hadoop": "hadoop",
    "hive": "apache hive",
    "alteryx": "alteryx",
    "qlik": "qlik",
    "qlikview": "qlik",
    "qliksense": "qlik",
    "qlik sense": "qlik",
    "ssrs": "ssrs",
    "ssis": "ssis",
    "ssas": "ssas",
    "dax": "dax",
    "power query": "power query",
    "looker studio": "looker",
    "google data studio": "looker",
    "data studio": "looker",
    "ml": "machine learning",
    "machine learning": "machine learning",
    "deep learning": "deep learning",
    "ai": "artificial intelligence",
    "artificial intelligence": "artificial intelligence",
    "nlp": "nlp",
    "natural language processing": "nlp",
    "statistics": "statistics",
    "statistical analysis": "statistics",
    "a/b testing": "a/b testing",
    "ab testing": "a/b testing",
    "google analytics": "google analytics",
    "ga4": "google analytics",
    "linux": "linux",
    "bash": "bash",
    "terraform": "terraform",
    "jira": "jira",
    "salesforce": "salesforce",
    "sap": "sap",
    "oracle": "oracle",
    "mongodb": "mongodb",
    "redis": "redis",
    "fastapi": "fastapi",
    "django": "django",
    "flask": "flask",
    "rag": "rag",
    "langchain": "langchain",
    "langgraph": "langgraph",
}

_SOFT_SKILL_FILLER: set[str] = {
    "communication",
    "communication skills",
    "teamwork",
    "team player",
    "problem solving",
    "problem-solving",
    "hardworking",
    "attention to detail",
    "interpersonal skills",
    "time management",
    "critical thinking",
    "analytical skills",
}


def annualise_amount(amount: float, period: SalaryPeriod) -> float:
    """Convert a salary amount in the given period to an annualised figure."""
    if amount < 0:
        raise ValueError(f"Salary amount must be non-negative, got {amount}.")
    multiplier = _PERIOD_MULTIPLIERS.get(period, 1.0)
    return amount * multiplier


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    """Convert an amount between currencies using the static FX_RATES_TO_USD table."""
    src = from_currency.strip().upper()
    dst = to_currency.strip().upper()
    if src == dst:
        return amount
    if src not in FX_RATES_TO_USD:
        raise ValueError(f"Unsupported source currency for FX conversion: {src!r}")
    if dst not in FX_RATES_TO_USD:
        raise ValueError(f"Unsupported target currency for FX conversion: {dst!r}")
    usd_value = amount * FX_RATES_TO_USD[src]
    return usd_value / FX_RATES_TO_USD[dst]


def posting_midpoint_salary(posting: Posting) -> float | None:
    """Return the midpoint of salary_min/salary_max, or whichever bound is present."""
    if posting.salary_min is not None and posting.salary_max is not None:
        return (posting.salary_min + posting.salary_max) / 2.0
    if posting.salary_min is not None:
        return posting.salary_min
    if posting.salary_max is not None:
        return posting.salary_max
    return None


def percentile(sorted_values: list[float], q: float) -> float:
    """Compute linear-interpolation percentile (0.0 <= q <= 1.0) on a sorted list."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty list.")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"Quantile must be between 0 and 1, got {q}.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])

    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def sanity_bounds_annual(currency: str) -> tuple[float, float]:
    """Return (floor, ceiling) plausible annual salary bounds in the target currency."""
    ccy = currency.strip().upper()
    floor = convert_currency(MIN_PLAUSIBLE_ANNUAL_USD, "USD", ccy)
    ceiling = convert_currency(MAX_PLAUSIBLE_ANNUAL_USD, "USD", ccy)
    return floor, ceiling


def trim_salary_outliers(
    annual_values: list[float],
    currency: str,
) -> tuple[list[float], int]:
    """Drop implausible salaries below floor/above ceiling, plus p1-p99 tails on >=20 items."""
    if not annual_values:
        return [], 0

    floor, ceiling = sanity_bounds_annual(currency)
    plausible = [v for v in annual_values if floor <= v <= ceiling]

    if len(plausible) >= OUTLIER_TRIM_MIN_SAMPLES:
        sorted_vals = sorted(plausible)
        low_cut = percentile(sorted_vals, SALARY_TRIM_LOWER_QUANTILE)
        high_cut = percentile(sorted_vals, SALARY_TRIM_UPPER_QUANTILE)
        trimmed = [v for v in sorted_vals if low_cut <= v <= high_cut]
    else:
        trimmed = sorted(plausible)

    n_dropped = len(annual_values) - len(trimmed)
    return trimmed, n_dropped


def _pick_target_currency(postings: list[Posting], requested_currency: str | None) -> str:
    if requested_currency and requested_currency.strip():
        return requested_currency.strip().upper()
    currencies = [p.currency.strip().upper() for p in postings if p.currency]
    if not currencies:
        return "USD"
    return Counter(currencies).most_common(1)[0][0]


def compute_comp_stats(
    postings: list[Posting],
    target_currency: str | None = None,
) -> tuple[CompStats, list[str]]:
    """Compute normalized annual compensation statistics and quality/assumption flags."""
    resolved_currency = _pick_target_currency(postings, target_currency)
    flags: list[str] = []

    if not postings:
        flags.append("no postings available for compensation analysis")
        return (
            CompStats(
                currency=resolved_currency,
                period="annual",
                n_disclosed=0,
                disclosure_rate=0.0,
                median=None,
                p25=None,
                p75=None,
                n_predicted_excluded=0,
            ),
            flags,
        )

    n_predicted_excluded = 0
    annual_disclosed: list[float] = []
    fx_converted = False

    for posting in postings:
        midpoint = posting_midpoint_salary(posting)
        if midpoint is None:
            continue
        if posting.salary_is_predicted:
            n_predicted_excluded += 1
            continue

        annual = annualise_amount(midpoint, posting.salary_period)
        src_ccy = posting.currency.strip().upper()
        if src_ccy != resolved_currency:
            annual = convert_currency(annual, src_ccy, resolved_currency)
            fx_converted = True
        annual_disclosed.append(annual)

    cleaned, n_outliers_dropped = trim_salary_outliers(annual_disclosed, resolved_currency)
    n_disclosed = len(cleaned)
    disclosure_rate = round(n_disclosed / len(postings), 4)

    if fx_converted:
        flags.append(
            f"converted salaries to {resolved_currency} using static FX table (as of {FX_RATES_AS_OF})"
        )
    if n_predicted_excluded > 0:
        flags.append(
            f"excluded {n_predicted_excluded} predicted salary values from disclosed pay"
        )
    if n_outliers_dropped > 0:
        flags.append(f"dropped {n_outliers_dropped} salary outlier(s) during normalization")

    if n_disclosed < MIN_DISCLOSED_SALARIES:
        flags.append(
            f"fewer than {MIN_DISCLOSED_SALARIES} disclosed salaries ({n_disclosed}); compensation percentiles omitted"
        )
        return (
            CompStats(
                currency=resolved_currency,
                period="annual",
                n_disclosed=n_disclosed,
                disclosure_rate=disclosure_rate,
                median=None,
                p25=None,
                p75=None,
                n_predicted_excluded=n_predicted_excluded,
            ),
            flags,
        )

    if disclosure_rate < 0.25:
        flags.append(f"pay disclosed in only {round(disclosure_rate * 100)}% of postings")

    sorted_cleaned = sorted(cleaned)
    p25 = round(percentile(sorted_cleaned, 0.25), 2)
    median = round(percentile(sorted_cleaned, 0.50), 2)
    p75 = round(percentile(sorted_cleaned, 0.75), 2)

    return (
        CompStats(
            currency=resolved_currency,
            period="annual",
            n_disclosed=n_disclosed,
            disclosure_rate=disclosure_rate,
            median=median,
            p25=p25,
            p75=p75,
            n_predicted_excluded=n_predicted_excluded,
        ),
        flags,
    )


def compute_demand_stats(
    postings: list[Posting],
    api_total: int,
    *,
    as_of: datetime | None = None,
) -> DemandStats:
    """Compute deterministic demand volume, 14-day recency, and top employers."""
    n_relevant = len(postings)
    if n_relevant == 0:
        return DemandStats(
            n_relevant=0,
            api_total=max(0, api_total),
            pct_last_14d=0.0,
            top_employers=[],
        )

    ref_time = as_of or datetime.now(timezone.utc)
    if ref_time.tzinfo is None:
        ref_time = ref_time.replace(tzinfo=timezone.utc)
    cutoff = ref_time - timedelta(days=14)

    recent_count = 0
    employer_counts: Counter[str] = Counter()
    for posting in postings:
        created = (
            posting.created
            if posting.created.tzinfo
            else posting.created.replace(tzinfo=timezone.utc)
        )
        if created >= cutoff:
            recent_count += 1
        company = posting.company.strip()
        if company:
            employer_counts[company] += 1

    pct_last_14d = round((recent_count / n_relevant) * 100.0, 2)
    top_employers = [
        EmployerCount(name=name, count=count)
        for name, count in employer_counts.most_common(TOP_EMPLOYERS_LIMIT)
    ]

    return DemandStats(
        n_relevant=n_relevant,
        api_total=max(n_relevant, api_total),
        pct_last_14d=pct_last_14d,
        top_employers=top_employers,
    )


def clean_skill_surface(raw_skill: str) -> str:
    """Lowercase, strip punctuation edges, and collapse whitespace."""
    cleaned = raw_skill.strip().lower()
    cleaned = cleaned.replace("_", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.strip(".,;:()[]{}\"'`•-")
    return cleaned


def normalize_skill(
    raw_skill: str,
    *,
    custom_aliases: dict[str, str] | None = None,
) -> str:
    """Normalize a skill string via surface cleanup, built-in aliases, and LLM aliases."""
    surface = clean_skill_surface(raw_skill)
    if not surface or surface in _SOFT_SKILL_FILLER:
        return ""

    canonical = SKILL_ALIASES.get(surface, surface)
    if custom_aliases and canonical in custom_aliases:
        mapped = clean_skill_surface(custom_aliases[canonical])
        canonical = SKILL_ALIASES.get(mapped, mapped)
    elif custom_aliases and surface in custom_aliases:
        mapped = clean_skill_surface(custom_aliases[surface])
        canonical = SKILL_ALIASES.get(mapped, mapped)

    if not canonical or canonical in _SOFT_SKILL_FILLER:
        return ""
    return canonical


def collect_long_tail_skills(batch_results: list[BatchResult]) -> list[str]:
    """Return sorted distinct normalized skill strings not yet in built-in SKILL_ALIASES."""
    long_tail: set[str] = set()
    for batch in batch_results:
        for item in batch.items:
            for raw in item.skills:
                surface = clean_skill_surface(raw)
                if not surface or surface in _SOFT_SKILL_FILLER:
                    continue
                if surface not in SKILL_ALIASES:
                    long_tail.add(surface)
    return sorted(long_tail)


def merge_skill_counts(
    postings: list[Posting],
    batch_results: list[BatchResult],
    *,
    custom_aliases: dict[str, str] | None = None,
    limit: int = TOP_SKILLS_LIMIT,
) -> tuple[list[SkillStat], int]:
    """Merge extracted batch skills, counting each canonical skill at most once per posting."""
    valid_ids = {p.id for p in postings}
    n_relevant = len(postings)
    if n_relevant == 0:
        return [], 0

    skills_by_posting: dict[str, set[str]] = {}
    for batch in batch_results:
        for item in batch.items:
            if item.posting_id not in valid_ids:
                continue
            posting_set = skills_by_posting.setdefault(item.posting_id, set())
            for raw in item.skills:
                norm = normalize_skill(raw, custom_aliases=custom_aliases)
                if norm:
                    posting_set.add(norm)

    counts: Counter[str] = Counter()
    for posting_skills in skills_by_posting.values():
        for skill in posting_skills:
            counts[skill] += 1

    top_skills = [
        SkillStat(
            name=name,
            count=count,
            share=min(1.0, round(count / n_relevant, 4)),
        )
        for name, count in counts.most_common(limit)
    ]
    return top_skills, len(skills_by_posting)


def compute_outlook_signals(
    demand: DemandStats,
    comp: CompStats,
    skills: list[SkillStat],
) -> OutlookSignals:
    """Compute deterministic demand-pressure signals and suggested hiring outlook."""
    notes: list[str] = []

    # 1. Volume & freshness (demand pressure proxy)
    if demand.n_relevant < 10:
        volume_score = -1
        notes.append(f"Very thin sample ({demand.n_relevant} postings) indicates niche scarcity (-1).")
    elif (
        demand.api_total >= OUTLOOK_HIGH_VOLUME_THRESHOLD
        and demand.pct_last_14d >= OUTLOOK_FRESHNESS_HIGH_PCT
    ):
        volume_score = -1
        notes.append(
            f"High active demand ({demand.api_total} total, {demand.pct_last_14d:.1f}% in last 14d) increases competition (-1)."
        )
    elif demand.api_total < OUTLOOK_LOW_VOLUME_THRESHOLD:
        volume_score = 1
        notes.append(f"Moderate/low competing volume ({demand.api_total} total postings) (+1).")
    else:
        volume_score = 0
        notes.append(
            f"Balanced market volume ({demand.api_total} total, {demand.pct_last_14d:.1f}% recent) (0)."
        )

    # 2. Employer competition (top-5 concentration)
    if demand.n_relevant > 0 and demand.top_employers:
        top5_count = sum(emp.count for emp in demand.top_employers[:5])
        top5_share = top5_count / demand.n_relevant
        if top5_share >= OUTLOOK_CONCENTRATED_TOP5_SHARE:
            competition_score = 1
            notes.append(
                f"Concentrated hiring: top 5 employers account for {round(top5_share * 100)}% of postings (+1)."
            )
        elif top5_share < 0.35 and demand.n_relevant >= 20:
            competition_score = -1
            notes.append(
                f"Fragmented demand: top 5 employers hold only {round(top5_share * 100)}% across many competing firms (-1)."
            )
        else:
            competition_score = 0
            notes.append(f"Moderate employer spread (top 5 share {round(top5_share * 100)}%) (0).")
    else:
        competition_score = 0
        notes.append("Insufficient employer metadata for competition scoring (0).")

    # 3. Compensation dispersion (P75 / P25)
    if comp.p25 and comp.p75 and comp.p25 > 0:
        dispersion = comp.p75 / comp.p25
        if dispersion >= OUTLOOK_HIGH_DISPERSION_RATIO:
            compensation_score = -1
            notes.append(f"Wide salary dispersion (P75/P25={dispersion:.2f}x) complicates offer benchmarking (-1).")
        elif dispersion <= 1.4:
            compensation_score = 1
            notes.append(f"Tight salary band (P75/P25={dispersion:.2f}x) simplifies compensation alignment (+1).")
        else:
            compensation_score = 0
            notes.append(f"Normal salary dispersion (P75/P25={dispersion:.2f}x) (0).")
    else:
        compensation_score = 0
        notes.append("Disclosed pay data unavailable or too sparse for dispersion scoring (0).")

    # 4. Skill stringency (number of skills appearing in >=30% of postings)
    core_skill_count = sum(1 for s in skills if s.share >= 0.30)
    if core_skill_count >= OUTLOOK_HIGH_SKILL_STRINGENCY:
        skill_stringency_score = -1
        notes.append(f"High skill stringency ({core_skill_count} skills required in >=30% of postings) (-1).")
    elif core_skill_count <= 2:
        skill_stringency_score = 1
        notes.append(f"Focused core skill set ({core_skill_count} skills in >=30% of postings) (+1).")
    else:
        skill_stringency_score = 0
        notes.append(f"Standard skill breadth ({core_skill_count} skills in >=30% of postings) (0).")

    total_score = (
        volume_score + competition_score + compensation_score + skill_stringency_score
    )
    if total_score >= OUTLOOK_FAVOURABLE_MIN_SCORE:
        suggested: OutlookRating = "Favourable"
    elif total_score <= OUTLOOK_HARD_TO_FILL_MAX_SCORE:
        suggested = "Hard to fill"
    else:
        suggested = "Competitive"

    return OutlookSignals(
        volume_score=volume_score,
        competition_score=competition_score,
        compensation_score=compensation_score,
        skill_stringency_score=skill_stringency_score,
        total_score=total_score,
        suggested_rating=suggested,
        signal_notes=notes,
    )


def assemble_market_stats(
    postings: list[Posting],
    api_total: int,
    batch_results: list[BatchResult],
    *,
    target_currency: str | None = None,
    custom_aliases: dict[str, str] | None = None,
    as_of: datetime | None = None,
) -> tuple[MarketStats, int]:
    """Compute complete MarketStats and return (stats, postings_with_skill_coverage)."""
    demand = compute_demand_stats(postings, api_total, as_of=as_of)
    comp, comp_flags = compute_comp_stats(postings, target_currency=target_currency)
    skills, covered_count = merge_skill_counts(
        postings,
        batch_results,
        custom_aliases=custom_aliases,
    )
    outlook_signals = compute_outlook_signals(demand, comp, skills)

    quality_flags = list(comp_flags)
    quality_flags.append("descriptions are Adzuna snippets (not full job descriptions)")
    if postings and covered_count < len(postings):
        # Note: postings with 0 extracted skills may simply list no skills in the snippet,
        # while failed batches also reduce coverage; batch failure warnings live in run_notes.
        pass

    return (
        MarketStats(
            demand=demand,
            comp=comp,
            skills=skills,
            quality_flags=quality_flags,
            outlook_signals=outlook_signals,
        ),
        covered_count,
    )

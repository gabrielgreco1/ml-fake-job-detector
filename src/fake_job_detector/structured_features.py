from __future__ import annotations

import re

import pandas as pd


TEXT_LENGTH_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]

TEXT_SIGNAL_SOURCE_COLUMNS = [
    "description",
    "requirements",
    "benefits",
    "company_profile",
]

SCAMMY_PHRASE_PATTERNS = [
    r"no skills required",
    r"no experience necessary",
    r"easy money",
    r"make money",
    r"cash in on",
    r"extra cash",
    r"guarantee plus commission",
    r"work from home",
    r"internet base business",
    r"redirect to our main website",
    r"dealer/applicator",
    r"part-?time\s?\$\d+\s?per\s?a?\s?week",
]

PII_COLLECTION_PATTERNS = [
    r"send your resume to",
    r"send your cv to",
    r"add (?:me|us) on",
    r"yahoo messenger",
    r"\bskype\b",
    r"contact (?:us|me) (?:via|on) (?:email|phone|skype)",
]

AGGREGATOR_PATTERNS = [
    r"\d{2,}\+?\s*job openings",
    r"more openings on our website",
    r"click apply now and (?:redirect|visit)",
    r"apply on our (?:website|portal)",
]

CURRENCY_PER_UNIT_PATTERN = re.compile(
    r"\$\s?\d{1,3}(?:[.,]\d{1,3})?\s?(?:/|per|a)\s?(?:hour|hr|week|day|month|wk)",
    flags=re.IGNORECASE,
)

PROFESSIONAL_JARGON_PATTERNS = [
    r"\bgaap\b",
    r"\bautocad\b|\bautodesk\b|\binventor\b",
    r"\bsdlc\b|\bagile\s?scrum\b",
    r"\bhydrogeology\b|\bgroundwater\b|\benvironmental consulting\b",
    r"\bphd\b|\bdoctorate\b|\bmaster'?s?\s?degree\b|\bbachelor'?s?\s?degree\b",
    r"\bsap\b|\bcrm\b|\betl\b|\bssis\b|\bssrs\b",
    r"\bperioperative\b|\bcgmp\b|\bsop\b|\bhipaa\b",
    r"\bkubernetes\b|\bdocker\b|\bterraform\b",
    r"\bquickbooks\b|\bsap\s?fico\b|\boracle\s?financials\b",
    r"\baccounts receivable\b|\baccounts payable\b|\bgeneral ledger\b",
]

_URL_TOKEN = "#URL_"
_EMAIL_TOKEN = "#EMAIL_"
_PHONE_TOKEN = "#PHONE_"

_SCAMMY_PHRASE_REGEX = [re.compile(p, re.IGNORECASE) for p in SCAMMY_PHRASE_PATTERNS]
_PII_REGEX = [re.compile(p, re.IGNORECASE) for p in PII_COLLECTION_PATTERNS]
_AGGREGATOR_REGEX = [re.compile(p, re.IGNORECASE) for p in AGGREGATOR_PATTERNS]
_PRO_JARGON_REGEX = [re.compile(p, re.IGNORECASE) for p in PROFESSIONAL_JARGON_PATTERNS]

_SENTENCE_SPLIT_REGEX = re.compile(r"[\.!?]+")
_WORD_REGEX = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")

TEXT_SIGNAL_NUMERIC_COLUMNS = [
    "n_urls",
    "n_emails",
    "n_phones",
    "scammy_phrase_count",
    "pii_collection_signal",
    "aggregator_signal",
    "currency_per_unit_signal",
    "description_density",
    "unique_word_ratio",
    "professional_jargon_count",
]

MISSING_FLAG_COLUMNS = [
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]

STRUCTURED_CATEGORICAL_COLUMNS = [
    "location",
    "department",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]

STRUCTURED_NUMERIC_COLUMNS = [
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "has_salary_range",
    "salary_min",
    "salary_max",
    "salary_span",
    "title_len",
    "company_profile_len",
    "description_len",
    "requirements_len",
    "benefits_len",
    "location_missing",
    "department_missing",
    "salary_range_missing",
    "company_profile_missing",
    "description_missing",
    "requirements_missing",
    "benefits_missing",
    "employment_type_missing",
    "required_experience_missing",
    "required_education_missing",
    "industry_missing",
    "function_missing",
    *TEXT_SIGNAL_NUMERIC_COLUMNS,
]


def build_structured_feature_frame(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    feature_df = df.copy()

    for column in TEXT_LENGTH_COLUMNS:
        if column in feature_df.columns:
            feature_df[f"{column}_len"] = feature_df[column].fillna("").astype(str).str.len()

    for column in MISSING_FLAG_COLUMNS:
        if column in feature_df.columns:
            feature_df[f"{column}_missing"] = feature_df[column].isna().astype(int)

    feature_df = add_salary_features(feature_df)
    feature_df = add_text_signal_features(feature_df)

    categorical_columns = [
        column for column in STRUCTURED_CATEGORICAL_COLUMNS if column in feature_df.columns
    ]
    numeric_columns = [
        column for column in STRUCTURED_NUMERIC_COLUMNS if column in feature_df.columns
    ]

    selected_columns = [*categorical_columns, *numeric_columns]
    return feature_df[selected_columns], categorical_columns, numeric_columns


def add_text_signal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona sinais textuais ao DataFrame estruturado.

    Os sinais visam dar ao modelo evidência direta de fraude/legitimidade que
    não dependa de `*_missing`, atacando o problema dos FPs em anúncios
    legítimos com pouca metadata.
    """
    feature_df = df.copy()

    combined_text = _combined_text_series(feature_df)
    description_text = (
        feature_df.get("description", pd.Series("", index=feature_df.index))
        .fillna("")
        .astype(str)
    )

    feature_df["n_urls"] = combined_text.str.count(re.escape(_URL_TOKEN)).astype(int)
    feature_df["n_emails"] = combined_text.str.count(re.escape(_EMAIL_TOKEN)).astype(int)
    feature_df["n_phones"] = combined_text.str.count(re.escape(_PHONE_TOKEN)).astype(int)

    feature_df["scammy_phrase_count"] = combined_text.map(
        lambda text: _count_regex_hits(text, _SCAMMY_PHRASE_REGEX)
    ).astype(int)
    feature_df["pii_collection_signal"] = combined_text.map(
        lambda text: int(_any_regex_hit(text, _PII_REGEX))
    ).astype(int)
    feature_df["aggregator_signal"] = combined_text.map(
        lambda text: int(_any_regex_hit(text, _AGGREGATOR_REGEX))
    ).astype(int)
    feature_df["currency_per_unit_signal"] = combined_text.map(
        lambda text: int(bool(CURRENCY_PER_UNIT_PATTERN.search(text)))
    ).astype(int)
    feature_df["professional_jargon_count"] = combined_text.map(
        lambda text: _count_regex_hits(text, _PRO_JARGON_REGEX)
    ).astype(int)

    feature_df["description_density"] = description_text.map(_description_density)
    feature_df["unique_word_ratio"] = description_text.map(_unique_word_ratio)

    return feature_df


def _combined_text_series(df: pd.DataFrame) -> pd.Series:
    parts: list[pd.Series] = []
    for column in TEXT_SIGNAL_SOURCE_COLUMNS:
        if column in df.columns:
            parts.append(df[column].fillna("").astype(str))
    if not parts:
        return pd.Series([""] * len(df), index=df.index)
    combined = parts[0]
    for extra in parts[1:]:
        combined = combined.str.cat(extra, sep=" ")
    return combined


def _count_regex_hits(text: str, patterns: list[re.Pattern[str]]) -> int:
    if not text:
        return 0
    return sum(1 for pattern in patterns if pattern.search(text))


def _any_regex_hit(text: str, patterns: list[re.Pattern[str]]) -> bool:
    if not text:
        return False
    return any(pattern.search(text) for pattern in patterns)


def _description_density(text: str) -> float:
    if not text:
        return 0.0
    sentences = [s for s in _SENTENCE_SPLIT_REGEX.split(text) if s.strip()]
    n_sentences = max(1, len(sentences))
    return float(len(text)) / float(n_sentences)


def _unique_word_ratio(text: str) -> float:
    if not text:
        return 0.0
    tokens = _WORD_REGEX.findall(text.lower())
    if not tokens:
        return 0.0
    return float(len(set(tokens))) / float(len(tokens))


def add_salary_features(df: pd.DataFrame) -> pd.DataFrame:
    feature_df = df.copy()

    if "salary_range" not in feature_df.columns:
        feature_df["has_salary_range"] = 0
        feature_df["salary_min"] = pd.NA
        feature_df["salary_max"] = pd.NA
        feature_df["salary_span"] = pd.NA
        return feature_df

    parsed_salary = feature_df["salary_range"].apply(parse_salary_range)
    feature_df["salary_min"] = parsed_salary.apply(lambda value: value[0])
    feature_df["salary_max"] = parsed_salary.apply(lambda value: value[1])
    feature_df["has_salary_range"] = parsed_salary.apply(
        lambda value: int(value[0] is not None or value[1] is not None)
    )
    feature_df["salary_span"] = feature_df["salary_max"] - feature_df["salary_min"]
    return feature_df


def parse_salary_range(raw_value: object) -> tuple[float | None, float | None]:
    if pd.isna(raw_value):
        return (None, None)

    text = str(raw_value).strip()
    if not text:
        return (None, None)

    numbers = [
        float(match.replace(",", ""))
        for match in re.findall(r"\d[\d,]*\.?\d*", text)
    ]

    if not numbers:
        return (None, None)
    if len(numbers) == 1:
        return (numbers[0], numbers[0])
    return (numbers[0], numbers[1])


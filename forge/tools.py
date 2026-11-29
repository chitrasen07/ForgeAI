from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, ConfigDict

from forge.schemas import Requirements
from forge.textutil import tokenize

ID_PATTERN = re.compile(r"\b[A-Z]{2,}-\d+\b")


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="ignore")


class CalculatorInput(ToolInput):
    expression: str


class CsvLookupInput(ToolInput):
    query: str
    limit: int = 5
    operation: str | None = None
    column: str | None = None
    match: str | None = None


class WeatherInput(ToolInput):
    location: str


class DateInput(ToolInput):
    timezone: str | None = None


@dataclass
class ToolContext:
    tables: list[dict[str, Any]]
    now: datetime | None = None


def safe_calculate(expression: str) -> float | int:
    expression = (expression or "").strip()
    if "=" in expression:
        expression = expression.split("=", 1)[0].strip()
    if not expression or len(expression) > 200:
        raise ValueError("Expression is empty or too long.")
    if re.search(r"[A-Za-z_]", expression):
        raise ValueError("Only arithmetic numbers and operators are allowed.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Expression could not be parsed.") from exc
    try:
        value = _eval_node(tree)
    except ZeroDivisionError as exc:
        raise ValueError("Division by zero.") from exc
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, float):
        return round(value, 6)
    return value


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return left % right
        if abs(right) > 8:
            raise ValueError("Exponent is too large.")
        return left**right
    raise ValueError("Unsupported arithmetic expression.")


def calculator(arguments: CalculatorInput, context: ToolContext) -> dict[str, Any]:
    try:
        value = safe_calculate(arguments.expression)
    except ZeroDivisionError as exc:
        raise ValueError("Division by zero.") from exc
    if abs(value) > 1_000_000_000_000:
        raise ValueError("Result is outside the allowed range.")
    return {"expression": arguments.expression, "result": value}


def csv_lookup(arguments: CsvLookupInput, context: ToolContext) -> dict[str, Any]:
    if arguments.operation in {"count", "min", "max", "filter"} and arguments.column:
        return _catalogue_operation(arguments, context)
    query = arguments.query.strip()
    if len(query) < 2:
        raise ValueError("Lookup query is too short.")
    limit = min(max(arguments.limit, 1), 10)
    terms = set(tokenize(query))
    matches: list[tuple[int, dict]] = []
    for table in context.tables:
        for row in table.get("rows", []):
            text = row.get("text") or " ".join(row.get("values", {}).values())
            haystack = text.lower()
            score = 0
            if query.lower() in haystack:
                score += 5
            score += sum(1 for term in terms if term in haystack)
            if score:
                matches.append(
                    (
                        score,
                        {
                            "document": table.get("document"),
                            "row": row.get("line"),
                            "score": score,
                            "values": row.get("values"),
                            "text": text,
                        },
                    )
                )
    matches.sort(key=lambda item: item[0], reverse=True)
    return {"query": query, "matches": [item[1] for item in matches[:limit]]}


def catalogue_arguments(question: str, tables: list[dict]) -> dict[str, Any] | None:
    """Plan a full-table count, comparison, or filter. A named row stays a normal lookup."""
    if not tables or _row_named(question, tables):
        return None
    columns: list[str] = []
    for table in tables:
        for column in table.get("columns") or []:
            if column not in columns:
                columns.append(column)
    column = _mentioned_column(question, columns)
    if column is None:
        return None
    if re.search(r"\b(how many|number of|count of)\b", question, re.I):
        return {
            "query": question,
            "limit": 12,
            "operation": "count",
            "column": column,
            "match": _choice_match(question, column, tables),
        }
    if re.search(r"\b(lowest|cheapest|smallest|highest|most expensive|maximum)\b", question, re.I):
        if not _column_is_numeric(column, tables):
            return None
        operation = "max" if re.search(r"\b(highest|most expensive|maximum)\b", question, re.I) else "min"
        return {"query": question, "limit": 3, "operation": operation, "column": column, "match": None}
    if re.search(r"\b(which|what|who)\b.{0,48}\b(not|without|non)\b", question, re.I):
        return {
            "query": question,
            "limit": 12,
            "operation": "filter",
            "column": column,
            "match": _choice_match(question, column, tables),
        }
    return None


def _catalogue_operation(arguments: CsvLookupInput, context: ToolContext) -> dict[str, Any]:
    column = arguments.column or ""
    collected: list[dict] = []
    for table in context.tables:
        for row in table.get("rows", []):
            values = row.get("values") or {}
            if column not in values:
                continue
            collected.append(
                {
                    "document": table.get("document"),
                    "row": row.get("line"),
                    "values": values,
                    "text": row.get("text") or "",
                    "_value": str(values.get(column, "")).strip(),
                }
            )
    if not collected:
        raise ValueError(f"Column {column} was not found in the uploaded tables.")
    target: float | None = None
    if arguments.operation in {"count", "filter"}:
        wanted = (arguments.match or "").lower()
        matched = [row for row in collected if not wanted or row["_value"].lower() == wanted]
    else:
        numbered = [(number, row) for row in collected if (number := _numeric(row["_value"])) is not None]
        if not numbered:
            raise ValueError(f"Column {column} has no numeric values.")
        target = min(number for number, _ in numbered) if arguments.operation == "min" else max(number for number, _ in numbered)
        matched = [row for number, row in numbered if number == target]
        wanted = None
    limit = min(max(arguments.limit, 1), 12)
    public = [{key: value for key, value in row.items() if key != "_value"} for row in matched[:limit]]
    value: Any = len(matched) if arguments.operation in {"count", "filter"} else _plain_number(target)
    return {
        "query": arguments.query,
        "operation": arguments.operation,
        "column": column,
        "match": arguments.match,
        "value": value,
        "match_count": len(matched),
        "matches": public,
    }


def _row_named(question: str, tables: list[dict]) -> bool:
    haystack = question.lower()
    for table in tables:
        for row in table.get("rows", []):
            values = row.get("values") or {}
            for key in ("name", "sku"):
                value = str(values.get(key) or values.get(key.upper()) or "").strip().lower()
                if len(value) >= 3 and value in haystack:
                    return True
    return False


def _column_phrases(column: str) -> list[str]:
    text = column.lower().replace("_", " ")
    text = re.sub(r"\b(usd|id|qty)\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    phrases = [text] if text else []
    if text.endswith(" days"):
        phrases.append(text[: -len(" days")])
    return [phrase for phrase in phrases if len(phrase) >= 3]


def _mentioned_column(question: str, columns: list[str]) -> str | None:
    haystack = question.lower()
    best: str | None = None
    best_len = 0
    for column in columns:
        for phrase in _column_phrases(column):
            if phrase in haystack and len(phrase) > best_len:
                best = column
                best_len = len(phrase)
    return best


def _column_values(column: str, tables: list[dict]) -> set[str]:
    found: set[str] = set()
    for table in tables:
        for row in table.get("rows", []):
            values = row.get("values") or {}
            if column in values:
                found.add(str(values[column]).strip().lower())
    return found


def _column_is_numeric(column: str, tables: list[dict]) -> bool:
    values = [value for value in _column_values(column, tables) if value]
    return bool(values) and all(_numeric(value) is not None for value in values)


def _choice_match(question: str, column: str, tables: list[dict]) -> str | None:
    values = _column_values(column, tables)
    if not values or not values <= {"yes", "no", "true", "false", "y", "n"}:
        return None
    negated = bool(re.search(r"\b(not|without|non)\b", question, re.I))
    positives = {"yes", "true", "y"}
    positive = next((item for item in values if item in positives), "yes")
    negative = next((item for item in values if item not in positives), "no")
    return negative if negated else positive


def _numeric(value: str) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", str(value).replace(",", ""))
    if not match:
        return None
    return float(match.group(0))


def _plain_number(value: float) -> int | float:
    if float(value).is_integer():
        return int(value)
    return round(float(value), 6)


def current_date(arguments: DateInput, context: ToolContext) -> dict[str, Any]:
    moment = context.now or datetime.now().astimezone()
    if arguments.timezone:
        try:
            moment = moment.astimezone(ZoneInfo(arguments.timezone))
        except Exception as exc:
            raise ValueError(f"Unknown timezone: {arguments.timezone}") from exc
    return {
        "iso": moment.isoformat(timespec="seconds"),
        "date": moment.date().isoformat(),
        "timezone": str(moment.tzinfo),
    }


WEATHER_LABELS = {
    0: "clear",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    61: "slight rain",
    63: "rain",
    80: "rain showers",
    95: "thunderstorm",
}


def weather(arguments: WeatherInput, context: ToolContext) -> dict[str, Any]:
    location = arguments.location.strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z .'-]{1,60}", location):
        raise ValueError("Location must be a place name.")
    with httpx.Client(timeout=15.0) as client:
        geo = client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
        )
        geo.raise_for_status()
        results = (geo.json() or {}).get("results") or []
        if not results:
            raise ValueError(f"No location found for {location}.")
        place = results[0]
        forecast_response = client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,weather_code,wind_speed_10m",
                "timezone": "auto",
            },
        )
        forecast_response.raise_for_status()
        body = forecast_response.json() or {}
    current = body.get("current") or {}
    code = current.get("weather_code")
    return {
        "location": place.get("name"),
        "country": place.get("country"),
        "latitude": place.get("latitude"),
        "longitude": place.get("longitude"),
        "temperature_c": current.get("temperature_2m"),
        "wind_speed": current.get("wind_speed_10m"),
        "weather": WEATHER_LABELS.get(code, f"code {code}"),
        "timezone": body.get("timezone"),
    }


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    model: type[ToolInput]
    handler: Any

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.model.model_json_schema()}


REGISTRY: dict[str, ToolSpec] = {
    "calculator": ToolSpec(
        name="calculator",
        description="Evaluate a safe arithmetic expression made of numbers and + - * / // % ** and parentheses.",
        model=CalculatorInput,
        handler=calculator,
    ),
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Search a CSV catalogue, or count, filter, and compare a column across every row.",
        model=CsvLookupInput,
        handler=csv_lookup,
    ),
    "weather": ToolSpec(
        name="weather",
        description="Look up the current weather for a place name using the keyless Open-Meteo API.",
        model=WeatherInput,
        handler=weather,
    ),
    "current_date": ToolSpec(
        name="current_date",
        description="Return today's date and timezone. Optionally accept an IANA timezone name.",
        model=DateInput,
        handler=current_date,
    ),
}


def run_tool(name: str, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    spec = REGISTRY.get(name)
    if spec is None:
        return {"ok": False, "error": f"Unknown tool: {name}"}
    try:
        validated = spec.model.model_validate(arguments or {})
        data = spec.handler(validated, context)
        return {"ok": True, "data": data}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def validate_tool_names(names: list[str]) -> tuple[list[str], list[str]]:
    accepted: list[str] = []
    rejected: list[str] = []
    for name in names:
        if name in REGISTRY and name not in accepted:
            accepted.append(name)
        elif name not in REGISTRY:
            rejected.append(name)
    return accepted, rejected


def requirement_text(requirements: Requirements) -> str:
    """Tools are justified by the brief and the capabilities the agent must perform."""
    parts = [
        requirements.brief,
        requirements.agent_objective,
        " ".join(requirements.scope),
        " ".join(requirements.must_answer_topics),
        " ".join(requirements.required_capabilities),
    ]
    return "\n".join(part for part in parts if part)


def select_tools(requirements: Requirements) -> list[str]:
    text = requirement_text(requirements)
    selected: list[str] = []
    rules = {
        "calculator": [
            r"\bcalculat",
            r"\barithmetic\b",
            r"\border costs?\b",
            r"\btotal cost\b",
            r"\bmultiply\b",
        ],
        "csv_lookup": [
            r"\bcatalogue\b",
            r"\bcatalog\b",
            r"\bsku\b",
            r"\blookup\b",
            r"\btabular\b",
            r"\bcsv\b",
        ],
        "weather": [r"\bweather\b", r"\bforecast\b", r"\btemperature\b"],
        "current_date": [
            r"\bcurrent date\b",
            r"\btoday'?s date\b",
            r"\btimezone\b",
            r"\bwhat is the date\b",
        ],
    }
    for name, patterns in rules.items():
        if any(re.search(pattern, text, flags=re.I) for pattern in patterns):
            selected.append(name)
    return [name for name in selected if name in REGISTRY]


def resolve_tools(suggested: list[str], justified: list[str]) -> tuple[list[str], list[str]]:
    accepted, rejected = validate_tool_names(suggested)
    filtered = [name for name in accepted if name in justified]
    if filtered:
        return filtered, rejected
    return list(justified), rejected


def schemas_for(names: list[str]) -> list[dict[str, Any]]:
    return [REGISTRY[name].schema() for name in names if name in REGISTRY]

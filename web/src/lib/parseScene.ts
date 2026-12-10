export interface ParsedStream {
  status: "success" | "empty" | "missing";
  value: string;
}

/**
 * Parses Python-style dict strings stored in mmhd_showcase.json,
 * e.g. "{'status': 'success', 'value': 'hello'}" or "{'status': 'empty', 'value': ''}".
 */
export function parseStreamField(raw: string | undefined | null): ParsedStream {
  if (!raw || raw === "nan" || raw === "None") {
    return { status: "missing", value: "" };
  }

  const trimmed = raw.trim();
  if (!trimmed.startsWith("{")) {
    return trimmed.length > 0
      ? { status: "success", value: trimmed }
      : { status: "empty", value: "" };
  }

  const statusMatch = trimmed.match(/['"]status['"]\s*:\s*['"]([^'"]+)['"]/);
  const statusRaw = statusMatch?.[1] ?? "empty";
  const status: ParsedStream["status"] =
    statusRaw === "success" ? "success" : statusRaw === "missing" ? "missing" : "empty";

  const valueKeyMatch = trimmed.match(/['"]value['"]\s*:\s*/);
  if (!valueKeyMatch || valueKeyMatch.index === undefined) {
    return { status, value: "" };
  }

  const afterKey = trimmed.slice(valueKeyMatch.index + valueKeyMatch[0].length);
  const quoteChar = afterKey[0];
  if (quoteChar === "'" || quoteChar === '"') {
    // Extract up to the last matching quote before the closing '}'
    const lastBrace = afterKey.lastIndexOf("}");
    const inner = lastBrace > 0 ? afterKey.slice(1, lastBrace).trimEnd() : afterKey.slice(1);
    const value = inner.endsWith(quoteChar) ? inner.slice(0, -1) : inner;
    const cleaned = value.replace(/\\'/g, "'").replace(/\\"/g, '"').replace(/\\n/g, " ").trim();
    return { status: cleaned ? status : "empty", value: cleaned };
  }

  return { status, value: "" };
}

export function cleanTextField(raw: string | undefined | null): string {
  if (!raw || raw === "nan" || raw === "None" || raw === "null") {
    return "";
  }
  return raw.trim();
}

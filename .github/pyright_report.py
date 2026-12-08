"""Turn Pyright diagnostics into JUnit failures and GitHub file annotations."""

import json
import sys
from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, SubElement


def escape_command(text: str, *, property_value: bool = False) -> str:
    text = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return text.replace(":", "%3A").replace(",", "%2C") if property_value else text


def main(directory: Path, status: int) -> None:
    raw = (directory / "pyright.json").read_text(encoding="utf-8", errors="replace")
    stderr = (directory / "pyright.stderr").read_text(encoding="utf-8", errors="replace")
    if stderr:
        print(stderr, file=sys.stderr, end="")
    try:
        diagnostics = json.loads(raw)["generalDiagnostics"]
    except (KeyError, json.JSONDecodeError):
        diagnostics = []

    suite = Element("testsuite", name="Pyright")
    failures = 0
    for item in diagnostics:
        severity = item["severity"]
        if severity not in {"error", "warning"}:
            continue
        message = item["message"]
        file = item.get("file")
        location = "Pyright"
        properties = ""
        if file:
            path = Path(file)
            if path.is_relative_to(Path.cwd()):
                path = path.relative_to(Path.cwd())
            start = item["range"]["start"]
            line, column = start["line"] + 1, start["character"] + 1
            location = f"{path.as_posix()}:{line}:{column}"
            properties = f" file={escape_command(path.as_posix(), property_value=True)},line={line},col={column}"
        print(f"::{severity}{properties}::{escape_command(message)}")
        if severity == "error":
            case = SubElement(suite, "testcase", name=location, classname=item.get("rule") or "Pyright")
            SubElement(case, "failure", message=message.partition("\n")[0]).text = message
            failures += 1

    if status and not failures:
        case = SubElement(suite, "testcase", name="Pyright command", classname="Pyright")
        SubElement(case, "failure", message=f"Pyright exited with status {status}").text = stderr or raw
        failures = 1
    elif not failures:
        SubElement(suite, "testcase", name="Type check", classname="Pyright")
    suite.set("tests", str(len(suite)))
    suite.set("failures", str(failures))
    ElementTree(suite).write(directory / "pyright.xml", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))

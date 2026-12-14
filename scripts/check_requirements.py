
import configparser
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement

CONSTRAINTS_FILENAME = "constraints.txt"
CORE_REQUIREMENTS_FILENAME = "requirements.txt"
TORCH_REQUIREMENTS_FILENAME = "requirements-torch.txt"
EMBEDDING_CONFIG_FILENAME = "models.ini"
EMBEDDING_SECTION = "embedding"
EMBEDDING_BACKEND_KEY = "backend"
DEFAULT_EMBEDDING_BACKEND = "torch"
ROOT_DIR = Path(__file__).resolve().parent.parent


def _unsatisfied_lines(path: Path, report_absent: bool) -> list[str]:

    missing: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            requirement = Requirement(line)
        except InvalidRequirement:
            missing.append(line)
            continue
        try:
            installed_version = version(requirement.name)
        except PackageNotFoundError:
            if report_absent:
                missing.append(line)
            continue
        if requirement.specifier and not requirement.specifier.contains(installed_version, prereleases=True):
            missing.append(line)
    return missing


def embedding_backend(root: Path = ROOT_DIR) -> str:

    for name in (EMBEDDING_CONFIG_FILENAME, f"{EMBEDDING_CONFIG_FILENAME}.example"):
        path = root / "config" / name
        if not path.is_file():
            continue
        parser = configparser.ConfigParser(interpolation=None, strict=False)
        parser.read(path, encoding="utf-8")
        if parser.has_option(EMBEDDING_SECTION, EMBEDDING_BACKEND_KEY):
            return (parser.get(EMBEDDING_SECTION, EMBEDDING_BACKEND_KEY) or DEFAULT_EMBEDDING_BACKEND).strip().lower()
    return DEFAULT_EMBEDDING_BACKEND


def extra_requirement_files(root: Path = ROOT_DIR) -> list[Path]:

    if embedding_backend(root) != "torch":
        return []
    path = root / TORCH_REQUIREMENTS_FILENAME
    return [path] if path.is_file() else []


def requirement_files(root: Path = ROOT_DIR) -> list[Path]:

    core = root / CORE_REQUIREMENTS_FILENAME
    return ([core] if core.is_file() else []) + extra_requirement_files(root)


def find_missing(requirements_path: Path, constraints_path: Path | None = None) -> list[str]:

    missing = _unsatisfied_lines(requirements_path, report_absent=True)
    if constraints_path is not None and constraints_path.is_file():
        missing += _unsatisfied_lines(constraints_path, report_absent=False)
    return missing


def resolve_constraints_path(requirements_path: Path, given: str | None = None) -> Path | None:

    if given:
        return Path(given)
    candidate = requirements_path.parent / CONSTRAINTS_FILENAME
    return candidate if candidate.is_file() else None


def main() -> int:

    arguments = sys.argv[1:]
    if "--extra-files" in arguments:
        for path in extra_requirement_files():
            print(path)
        return 0
    if arguments:
        requirements_path = Path(arguments[0])
        constraints_path = resolve_constraints_path(requirements_path, arguments[1] if len(arguments) > 1 else None)
        for line in find_missing(requirements_path, constraints_path):
            print(line)
        return 0
    for path in requirement_files():
        for line in find_missing(path, resolve_constraints_path(path)):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())

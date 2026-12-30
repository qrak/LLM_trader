

from __future__ import annotations

import ast
import configparser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALLOWLIST: dict[str, str] = {
    "model_config.frequency_penalty": "optional sampling penalty, documented as a comment in the template",
    "model_config.presence_penalty": "optional sampling penalty, documented as a comment in the template",
    "model_config.freq_penalty": "legacy alias the loader still accepts for frequency_penalty",
    "model_config.pres_penalty": "legacy alias the loader still accepts for presence_penalty",
    "executor_api.intent_journal_path": "optional override; the default is derived from [directories] data_dir",
    "general.pair_exchanges": "optional per-row market list; absent means auto for every row, commented in the template",
    "general.pair_providers": "optional per-row market list; absent means default for every row, commented in the template",
    "general.strategy_profiles": "optional per-row strategy profile list; absent means default for every row, commented in the template",
    "dashboard.trusted_networks": "optional CIDR allowlist; absent means loopback only, commented in the template",
    "jev.url": "optional override; absent uses the provider endpoint, commented in the template",
    "jev.model": "optional override; absent uses the provider model, commented in the template",
    "jev.input_cost_per_million": "optional override; absent uses the provider price, commented in the template",
}
DEFAULT_OVERRIDE_ALLOWLIST: dict[str, str] = {
    "general.timezone": "the template recommends Europe/Warsaw; the loader falls back to the OS zone",
    "risk_management.stop_loss_type": "the template recommends hard; the loader fallback is soft",
    "risk_management.take_profit_type": "the template recommends hard; the loader fallback is soft",
    "model_config.opencode_reasoning_effort": "the template recommends high; the loader sends no parameter when unset",
    "model_config.commandcode_reasoning_effort": "the template recommends high; unset sends no parameter",
    "model_config.meta_reasoning_effort": "the template recommends max; unset sends no parameter",
    "model_config.custom_reasoning_effort": "the template leaves it empty; the loader also sends nothing when unset",
}


class ConfigContractChecker:
    def __init__(self, root: Path = PROJECT_ROOT) -> None:
        self.root = root
        self.src_dir = root / "src"
        self.loader_path = root / "src" / "config" / "loader.py"
        self.config_dir = root / "config"
        self.docs_path = root / "docs" / "CONFIGURATION.md"

    def _config_filenames(self) -> tuple[str, ...]:
        if not self.loader_path.exists():
            return ()
        tree = ast.parse(self.loader_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign):
                is_config_files = isinstance(node.target, ast.Name) and node.target.id == "CONFIG_FILES"
            elif isinstance(node, ast.Assign):
                is_config_files = any(
                    isinstance(target, ast.Name) and target.id == "CONFIG_FILES" for target in node.targets
                )
            else:
                continue
            if not is_config_files:
                continue
            value = node.value
            if not isinstance(value, ast.Tuple):
                continue
            names: list[str] = []
            valid = True
            for element in value.elts:
                if not isinstance(element, ast.Constant) or not isinstance(element.value, str):
                    valid = False
                    break
                names.append(element.value)
            if valid:
                return tuple(names)
        return ()

    def _read_ini(self, path: Path) -> dict[str, set[str]]:
        parser = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=("#", ";"))
        parser.optionxform = lambda optionstr: optionstr
        parser.read(path, encoding="utf-8")
        return {
            section: {
                key if section == "model_context_windows" else key.lower()
                for key in parser[section]
            }
            for section in parser.sections()
        }

    @staticmethod
    def _read_ini_values(path: Path) -> dict[str, dict[str, str]]:
        parser = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=("#", ";"))
        parser.optionxform = lambda optionstr: optionstr
        parser.read(path, encoding="utf-8")
        return {
            section: dict(parser.items(section))
            for section in parser.sections()
        }

    def _loader_reads(self) -> list[tuple[str, str, str]]:
        reads: list[tuple[str, str, str]] = []
        for path in sorted(self.src_dir.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            if "get_config" not in text:
                continue
            tree = ast.parse(text)
            relative = path.relative_to(self.root).as_posix()
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if not isinstance(node.func, ast.Attribute) or node.func.attr != "get_config":
                    continue
                arguments = node.args
                if len(arguments) < 2:
                    continue
                section, key = arguments[0], arguments[1]
                if not isinstance(section, ast.Constant) or not isinstance(key, ast.Constant):
                    continue
                if not isinstance(section.value, str) or not isinstance(key.value, str):
                    continue
                reads.append((section.value, key.value.lower(), f"{relative}:{node.lineno}"))
        return reads

    def _required_keys(self) -> dict[str, tuple[str, ...]]:
        tree = ast.parse(self.loader_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            target_names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if "REQUIRED_CONFIG_KEYS" not in target_names or not isinstance(node.value, ast.Dict):
                continue
            required: dict[str, tuple[str, ...]] = {}
            for section, keys in zip(node.value.keys, node.value.values, strict=True):
                if not isinstance(section, ast.Constant) or not isinstance(keys, ast.Tuple):
                    continue
                required[str(section.value)] = tuple(
                    str(element.value) for element in keys.elts if isinstance(element, ast.Constant)
                )
            return required
        return {}

    def _missing_from_example(self, example: dict[str, set[str]]) -> list[str]:
        violations: list[str] = []
        for section, key, where in sorted(set(self._loader_reads())):
            if section not in example:
                violations.append(
                    f"{where}: section [{section}] is missing from the config templates"
                )
            elif key not in example[section] and f"{section}.{key}" not in ALLOWLIST:
                violations.append(
                    f"{where}: [{section}] {key} is read by the loader but missing from the config templates"
                )
        return violations

    def _files_violations(self) -> tuple[list[str], dict[str, set[str]], set[str]]:
        violations: list[str] = []
        names = self._config_filenames()
        if not names:
            violations.append("src/config/loader.py: CONFIG_FILES is missing or not a tuple of strings")
            return violations, {}, set()
        templates: dict[str, dict[str, set[str]]] = {}
        owners: dict[str, str] = {}
        for name in names:
            path = self.config_dir / (name + ".example")
            if not path.exists():
                violations.append(f"config/{name}.example: template is missing for loader CONFIG_FILES entry")
                templates[name] = {}
                continue
            try:
                parsed = self._read_ini(path)
            except configparser.Error as exc:
                violations.append(f"config/{name}.example: {exc}")
                templates[name] = {}
                continue
            templates[name] = parsed
            for section in parsed:
                if section in owners:
                    violations.append(
                        f"config/{name}.example: section [{section}] also appears in config/{owners[section]}.example"
                    )
                else:
                    owners[section] = name
        expected_templates = {name + ".example" for name in names}
        if self.config_dir.exists():
            for path in sorted(self.config_dir.glob("*.ini.example")):
                if path.name not in expected_templates:
                    violations.append(
                        f"config/{path.name}: template is not listed in loader CONFIG_FILES"
                    )
        merged: dict[str, set[str]] = {}
        for parsed in templates.values():
            for section, keys in parsed.items():
                merged.setdefault(section, set()).update(keys)
        active_names: set[str] = set()
        for name in names:
            path = self.config_dir / name
            if not path.exists():
                continue
            active_names.add(name)
            try:
                parsed = self._read_ini(path)
            except configparser.Error as exc:
                violations.append(f"config/{name}: {exc}")
                continue
            for section in parsed:
                if section in owners and owners[section] != name:
                    violations.append(
                        f"config/{name}: section [{section}] is owned by config/{owners[section]}.ini"
                    )
        return violations, merged, active_names

    def _unknown_in_active_config(self, example: dict[str, set[str]]) -> list[str]:
        violations: list[str] = []
        for name in self._config_filenames():
            path = self.config_dir / name
            if not path.exists():
                continue
            try:
                active = self._read_ini(path)
            except configparser.Error:
                continue
            for section, keys in sorted(active.items()):
                for key in sorted(keys):
                    if section not in example:
                        violations.append(
                            f"config/{name}: section [{section}] does not exist in the config templates"
                        )
                    elif key not in example[section] and f"{section}.{key}" not in ALLOWLIST:
                        violations.append(
                            f"config/{name}: [{section}] {key} is not in the config templates; "
                            "a typo here is silently ignored by the loader"
                        )
        return violations

    def _required_in_example(self, example: dict[str, set[str]]) -> list[str]:
        violations: list[str] = []
        for section, keys in sorted(self._required_keys().items()):
            for key in keys:
                if section not in example or key not in example[section]:
                    violations.append(
                        f"REQUIRED_CONFIG_KEYS: [{section}] {key} is missing from the config templates"
                    )
        return violations

    def _documented_keys(self, example: dict[str, set[str]]) -> list[str]:
        if not self.docs_path.exists():
            return []
        known = {key for keys in example.values() for key in keys} | {entry.split(".", 1)[1] for entry in ALLOWLIST}
        violations: list[str] = []
        in_core_table = False
        for line in self.docs_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                in_core_table = stripped == "## Core settings"
                continue
            if not in_core_table or not stripped.startswith("| `"):
                continue
            key = stripped.split("`")[1].strip()
            if key and key not in known:
                violations.append(
                    f"docs/CONFIGURATION.md: key `{key}` is documented but absent from the config templates"
                )
        return violations

    def _loader_literal_defaults(self) -> dict[str, str]:
        if not self.loader_path.exists():
            return {}
        tree = ast.parse(self.loader_path.read_text(encoding="utf-8"))
        defaults: dict[str, str] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "get_config" or len(node.args) < 3:
                continue
            section, key, default = node.args[0], node.args[1], node.args[2]
            if not isinstance(section, ast.Constant):
                continue
            if not isinstance(key, ast.Constant):
                continue
            if not isinstance(default, ast.Constant):
                continue
            value = default.value
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                continue
            defaults[str(key.value)] = str(value)
        return defaults

    @staticmethod
    def _literal_default(node: ast.AST) -> object | None:
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, (bool, str, int, float)):
                return value
            return None
        if isinstance(node, (ast.List, ast.Tuple)):
            items: list[object] = []
            for element in node.elts:
                if not isinstance(element, ast.Constant):
                    return None
                value = element.value
                if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                    return None
                items.append(value)
            return items
        return None

    def _loader_default_values(self) -> dict[tuple[str, str], list[tuple[object, str]]]:
        if not self.loader_path.exists():
            return {}
        tree = ast.parse(self.loader_path.read_text(encoding="utf-8"))
        defaults: dict[tuple[str, str], list[tuple[object, str]]] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "get_config" or len(node.args) < 3:
                continue
            section, key, default = node.args[0], node.args[1], node.args[2]
            if not isinstance(section, ast.Constant) or not isinstance(key, ast.Constant):
                continue
            if not isinstance(section.value, str) or not isinstance(key.value, str):
                continue
            value = self._literal_default(default)
            if value is None:
                continue
            defaults.setdefault((section.value, key.value.lower()), []).append(
                (value, f"src/config/loader.py:{node.lineno}")
            )
        return defaults

    @staticmethod
    def _template_scalar(raw: str, key: str) -> object:
        text = raw.strip()
        if key == "cors_origins":
            if not text:
                return []
            if text == "*":
                return ["*"]
            return [origin.strip() for origin in text.split(",") if origin.strip()]
        lowered = text.lower()
        if lowered in ("true", "yes", "on"):
            return True
        if lowered in ("false", "no", "off"):
            return False
        try:
            return float(text)
        except ValueError:
            pass
        if "," in text:
            return [item.strip() for item in text.split(",") if item.strip()]
        return text

    @staticmethod
    def _normalized_value(value: object) -> tuple[str, object]:
        if isinstance(value, bool):
            return ("number", 1.0 if value else 0.0)
        if isinstance(value, (int, float)):
            return ("number", float(value))
        if isinstance(value, (list, tuple)):
            return ("list", tuple(str(item).strip().lower() for item in value))
        return ("text", str(value).strip())

    def _template_default_violations(self) -> list[str]:
        defaults = self._loader_default_values()
        violations: list[str] = []
        for path in sorted(self.config_dir.glob("*.ini.example")):
            try:
                values = self._read_ini_values(path)
            except configparser.Error as exc:
                violations.append(f"config/{path.name}: {exc}")
                continue
            for section, entries in values.items():
                if section == "model_context_windows":
                    continue
                for raw_key, raw_value in entries.items():
                    key = raw_key.lower()
                    qualified = f"{section}.{key}"
                    if qualified in ALLOWLIST or qualified in DEFAULT_OVERRIDE_ALLOWLIST:
                        continue
                    candidates = defaults.get((section, key))
                    if not candidates:
                        continue
                    template_value = self._template_scalar(raw_value, key)
                    normalized_template = self._normalized_value(template_value)
                    if any(
                        normalized_template == self._normalized_value(candidate)
                        for candidate, _ in candidates
                    ):
                        continue
                    expected, where = candidates[0]
                    violations.append(
                        f"config/{path.name}: [{section}] {key} = {raw_value.strip()!r} disagrees with the loader "
                        f"fallback {expected!r} at {where}; align the template and loader or add {qualified!r} "
                        "to DEFAULT_OVERRIDE_ALLOWLIST"
                    )
        return violations

    @staticmethod
    def _same_default(documented: str, actual: str) -> bool:
        if documented == actual:
            return True
        try:
            return float(documented) == float(actual)
        except (TypeError, ValueError):
            return False

    def _documented_defaults(self) -> list[str]:
        if not self.docs_path.exists():
            return []
        defaults = self._loader_literal_defaults()
        violations: list[str] = []
        in_core_table = False
        for line in self.docs_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                in_core_table = stripped == "## Core settings"
                continue
            if not in_core_table or not stripped.startswith("| `"):
                continue
            cells = [cell.strip() for cell in stripped.split("|")]
            if len(cells) < 4:
                continue
            key = cells[1].strip("`").strip()
            if key not in defaults:
                continue
            documented = cells[2].split(" (")[0].strip().strip("`")
            if not self._same_default(documented, defaults[key]):
                violations.append(
                    f"docs/CONFIGURATION.md: `{key}` default is documented as {documented!r}, "
                    f"the loader falls back to {defaults[key]!r}"
                )
        return violations

    def check(self) -> list[str]:
        violations, example, _active = self._files_violations()
        violations.extend(self._missing_from_example(example))
        violations.extend(self._unknown_in_active_config(example))
        violations.extend(self._required_in_example(example))
        violations.extend(self._documented_keys(example))
        violations.extend(self._documented_defaults())
        violations.extend(self._template_default_violations())
        return violations


def main() -> int:
    violations = ConfigContractChecker().check()
    if not violations:
        print("config contract OK")
        return 0
    for violation in violations:
        print(violation)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

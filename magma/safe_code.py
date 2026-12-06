"""Извлечение и ограниченное выполнение сгенерированного Python-кода."""
import ast
import json
import os
import re
import subprocess
import sys
import tempfile


_FORBIDDEN_NAMES = {
    "open", "input", "eval", "exec", "compile", "__import__", "exit", "quit",
    "globals", "locals", "vars", "dir", "breakpoint", "help", "memoryview",
}


def extract_code(text, header):
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.S | re.I)
    body = match.group(1) if match else text
    pos = body.find("def ")
    if pos >= 0:
        body = body[pos:]
    elif header not in body:
        body = header + "\n" + body
    return body.strip() + "\n"


def validate_code(code):
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return "синтаксическая ошибка: %s" % exc
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return "импорт запрещён условиями эксперимента"
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            return "запрещённое имя: %s" % node.id
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return "доступ к служебным атрибутам запрещён"
    return None


def run_tests(code, tests, timeout=3):
    """Возвращает (список bool, полученные repr, сообщение об ошибке)."""
    error = validate_code(code)
    if error:
        return [False] * len(tests), [None] * len(tests), error
    expressions = [expr for expr, _ in tests]
    harness = (
        "import json\n"
        "ns = {}\n"
        "code = json.loads(%r)\n"
        "expressions = json.loads(%r)\n"
        "exec(code, ns)\n"
        "out = []\n"
        "for expr in expressions:\n"
        "    try:\n"
        "        out.append({'repr': repr(eval(expr, ns))})\n"
        "    except Exception as exc:\n"
        "        out.append({'error': type(exc).__name__ + ': ' + str(exc)})\n"
        "print(json.dumps(out, ensure_ascii=False))\n"
        % (json.dumps(code), json.dumps(expressions))
    )

    def limits():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
            resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024,) * 2)
            resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024,) * 2)
        except Exception:
            pass

    try:
        with tempfile.TemporaryDirectory(prefix="magma-code-") as tmp:
            path = os.path.join(tmp, "check.py")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(harness)
            proc = subprocess.run(
                [sys.executable, "-I", "-S", path], capture_output=True, text=True,
                timeout=timeout, cwd=tmp, preexec_fn=limits,
                env={"PATH": "", "PYTHONDONTWRITEBYTECODE": "1"})
        if proc.returncode != 0:
            message = (proc.stderr or proc.stdout or "процесс завершился с ошибкой")[-500:]
            return [False] * len(tests), [None] * len(tests), message
        rows = json.loads(proc.stdout.strip().splitlines()[-1])
        actual = [row.get("repr") for row in rows]
        errors = [row.get("error") for row in rows if row.get("error")]
        ok = [a == expected for a, (_, expected) in zip(actual, tests)]
        return ok, actual, "; ".join(errors) if errors else None
    except Exception as exc:
        return [False] * len(tests), [None] * len(tests), type(exc).__name__ + ": " + str(exc)

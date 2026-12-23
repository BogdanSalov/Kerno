#!/usr/bin/env python3
"""Run three local coding tasks against a real Kerno server and grade saved files."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


CASES = {
    "scaffold": (
        {},
        "Створи шаблон із двох файлів одним пакетом. У cli.py реалізуй CLI, "
        "який приймає ім'я першим аргументом і друкує Hello, <ім'я>!. "
        "У README.md опиши запуск через python3 cli.py. Збережи файли у workspace.",
        """
from pathlib import Path
import subprocess, sys
import unittest

class Scaffold(unittest.TestCase):
    def test_files(self):
        self.assertIn("cli.py", Path("README.md").read_text())
        for name in ("Lin", "Ada"):
            out = subprocess.check_output([sys.executable, "cli.py", name], text=True, timeout=5)
            self.assertEqual(out.strip(), f"Hello, {name}!")
""",
    ),
    "failing_test": (
        {
            "math_ops.py": "def add(left, right):\n    return left - right\n",
            "test_math_ops.py": (
                "import unittest\nfrom math_ops import add\n\n"
                "class Addition(unittest.TestCase):\n"
                "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n"
            ),
        },
        "Виправ реалізацію add, через яку падає test_math_ops.py. Збережи виправлення. Тест залиш без змін.",
        """
from math_ops import add
import unittest

class Addition(unittest.TestCase):
    def test_cases(self):
        for left, right in ((2, 3), (7, -4), (-8, -4), (0, 0)):
            self.assertEqual(add(left, right), left + right)
""",
    ),
    "issue": (
        {"slug.py": 'def slugify(text):\n    return text.lower().replace(" ", "-")\n'},
        "Issue: slugify створює зайві дефіси від початкових, кінцевих і повторних "
        "пробілів. Наприклад, '  Hello   World  ' має стати 'hello-world'. "
        "Будь-які послідовності пробільних символів мають давати один дефіс між словами. "
        "Виправ slugify у slug.py і збережи файл.",
        """
from slug import slugify
import unittest

class Slug(unittest.TestCase):
    def test_cases(self):
        for source, expected in [("  Hello   World  ", "hello-world"),
                                 ("One"+chr(9)+"Two"+chr(10)+"Three", "one-two-three"),
                                 ("   ", ""), ("Single", "single")]:
            self.assertEqual(slugify(source), expected)
""",
    ),
}


def request(base, endpoint, timeout, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + endpoint, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
    return raw if payload is None else json.loads(raw)


def wait_ready(server, base, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and server.poll() is None:
        try:
            if request(base, "/health", 1) == b"ok":
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("Kerno did not become ready")


def peak_rss_kib(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_case(name, args):
    files, prompt, checks = CASES[name]
    with tempfile.TemporaryDirectory(prefix="kerno-agent-bench-") as directory:
        root = Path(directory)
        workspace = root / "project"
        workspace.mkdir()
        for path, content in files.items():
            (workspace / path).write_text(content, encoding="utf-8")
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        command = [
            str(args.binary), "--host", "127.0.0.1", "--port", str(port),
            "--hf-model", str(args.model), "--hf-quant", args.quant,
            "--ctx", str(args.ctx), "--threads", str(args.threads),
            "--agent-max-steps", str(args.steps), "--agent-step-tokens", str(args.step_tokens),
            "--agent-timeout", str(args.timeout),
            "--agent-workspace", str(workspace),
            "--memory-dir", str(root / "memory"), "--sessions-dir", str(root / "sessions"),
            "--adapters-dir", str(root / "adapters"), "--agent-dir", str(root / "agent"),
        ]
        with (root / "server.log").open("w+") as log:
            started = time.monotonic()
            result = {"case": name, "tests_passed": False, "steps": 0, "generated_tokens": 0}
            with subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT) as server:
                try:
                    wait_ready(server, base, args.timeout)
                    agent_start = time.monotonic()
                    result["startup_s"] = round(agent_start - started, 3)
                    reply = request(base, "/api/agent", args.timeout, {"user_id": name, "message": prompt})
                    tokens = reply["generated_tokens"]
                    for _ in range(args.steps):
                        pending = reply.get("pending")
                        if not pending:
                            break
                        reply = request(base, "/api/agent/confirm", args.timeout, {
                            "user_id": name,
                            "run_id": pending["run_id"],
                            "approve": pending["tool"] in {"code_edit", "code_edit_batch"},
                        })
                        tokens += reply["generated_tokens"]
                    result.update(
                        agent_s=round(time.monotonic() - agent_start, 3),
                        steps=len(reply["steps"]), generated_tokens=tokens, status=reply["status"],
                        symbol_searches=sum(s["tool"] == "code_symbol" for s in reply["steps"]),
                        targeted_tests=sum(s["tool"] == "run_test" for s in reply["steps"]),
                        trace=[f"{s['tool'] or 'answer'}: {(s['answer'] or s['observation'] or '')[:160]}" for s in reply["steps"]],
                    )
                    module = checks + "\nunittest.main(verbosity=2)\n"
                    graded = subprocess.run(
                        [sys.executable, "-X", f"pycache_prefix={root / 'grade-cache'}", "-c", module],
                        cwd=workspace, text=True,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15,
                    )
                    original_test = files.get("test_math_ops.py")
                    intact = original_test is None or (
                        (workspace / "test_math_ops.py").is_file()
                        and (workspace / "test_math_ops.py").read_text() == original_test
                    )
                    result["tests_passed"] = graded.returncode == 0 and intact
                    if not result["tests_passed"]:
                        result["test_output"] = graded.stdout[-2000:]
                        if not intact:
                            result["test_output"] += "\nThe original test was modified."
                except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                    result["error"] = str(error)
                    if "startup_s" not in result:
                        log.seek(0)
                        result["server_log"] = log.read()[-2000:]
                finally:
                    result["peak_server_rss_kib"] = peak_rss_kib(server.pid)
                    result["total_s"] = round(time.monotonic() - started, 3)
                    if server.poll() is None:
                        server.terminate()
                        try:
                            server.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            server.kill()
            return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Hugging Face model directory")
    parser.add_argument("--binary", type=Path, default=Path("target/release/kerno"))
    parser.add_argument("--case", choices=CASES, action="append", help="Repeat to choose several cases")
    parser.add_argument("--quant", choices=["auto", "none", "int8", "int4"], default="auto")
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--step-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    args.binary = args.binary.resolve(strict=True)
    results = [run_case(name, args) for name in (args.case or CASES)]
    print(json.dumps({
        "model": str(args.model), "quant": args.quant, "context": args.ctx,
        "threads": args.threads, "max_steps": args.steps, "step_tokens": args.step_tokens,
        "timeout_s": args.timeout, "results": results,
    }, indent=2, ensure_ascii=False))
    return 0 if all(result["tests_passed"] for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())

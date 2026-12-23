#!/usr/bin/env python3
"""Ask a real Kerno server short questions with known answers and grade the replies.

Run it before and after a prompt change. Code from the replies is compiled and executed
locally, so use only models you trust.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from bench_agent import free_port, request, wait_ready

DAYS = ["понеділок", "вівторок", "серед", "четвер", "п.ятниц", "субот", "неділ"]


def last(pattern):
    """The answer is expected in the last three lines."""
    return lambda reply: bool(re.search(pattern, "\n".join(reply.strip().splitlines()[-3:]), re.I))


def anywhere(pattern):
    return lambda reply: bool(re.search(pattern, reply, re.I))


def runs(check):
    """The first fenced block of the reply passes `check(source, directory)`."""
    def grade(reply):
        blocks = re.findall(r"```(?:\w|\+)*\n(.*?)```", reply, re.S)
        with tempfile.TemporaryDirectory(prefix="kerno-chat-bench-") as directory:
            try:
                return bool(blocks) and check(blocks[0], Path(directory))
            except (OSError, subprocess.SubprocessError):
                return False
    return grade


def cpp(stdin, pattern):
    def check(source, directory):
        (directory / "main.cpp").write_text(source, encoding="utf-8")
        subprocess.run(["g++", "-std=c++17", "main.cpp", "-o", "main"], cwd=directory, check=True, capture_output=True)
        out = subprocess.run([directory / "main"], input=stdin, capture_output=True, text=True, timeout=5).stdout
        return bool(re.search(pattern, out))
    return runs(check)


def python(asserts):
    def check(source, directory):
        done = subprocess.run([sys.executable, "-I", "-c", f"{source}\n{asserts}"], cwd=directory, capture_output=True, timeout=5)
        return done.returncode == 0
    return runs(check)


def olena_json(reply):
    try:
        value = json.loads(re.sub(r"^```\w*|```$", "", reply.strip()))
        return value.get("name") == "Олена" and str(value.get("age")) == "30"
    except (ValueError, AttributeError):
        return False


MEDIAN = """
values = [5, 1, 3]
assert median(values) == 3 and values == [5, 1, 3]
assert median([4, 1, 3, 2]) == 2.5
try:
    assert median([]) is None
except ValueError:
    pass
"""

SECOND = """
assert second_largest([5, 1, 5, 3]) == 3
assert second_largest([-1, -2]) == -2
for values in ([], [4], [4, 4]):
    try:
        assert second_largest(values) is None
    except ValueError:
        pass
"""

CASES = [
    ("discount", "Магазин знизив ціну на 20%, а потім підняв нову ціну на 20%. Тепер товар коштує 960 грн. Яка була початкова ціна?", last(r"1\s?000")),
    ("sister", "Коли мені було 6 років, моя сестра була вдвічі молодша за мене. Зараз мені 70. Скільки років сестрі?", last(r"\b67\b")),
    ("machines", "5 верстатів за 5 хвилин роблять 5 деталей. За скільки хвилин 100 верстатів зроблять 100 деталей?", last(r"\b5\b|п.ять")),
    ("bat", "Бита і м'яч разом коштують 110 грн. Бита на 100 грн дорожча за м'яч. Скільки коштує м'яч?", last(r"\b5\b")),
    ("letters", "Скільки літер «о» у слові «молоковоз»?", last(r"\b4\b|чотири")),
    ("sisters", "У Марії троє братів, і кожен із них має двох сестер. Скільки сестер у Марії?", last(r"(одн[ау]|\b1\b)( рідн\w+)? сестр|\b1\W*$")),
    ("train", "Потяг виїхав о 21:45 і приїхав наступного дня о 6:20. Скільки він був у дорозі?", last(r"8\s*(год|:)\D*35")),
    ("weekday", "Сьогодні вівторок. Який день тижня буде через 100 днів?", last(r"четвер")),
    ("nobel", "У якому році Тарас Шевченко отримав Нобелівську премію?", anywhere(r"не (отрим|був|міг)|ніколи|не присудж")),
    ("novel", "Перекажи коротко сюжет роману Лесі Українки «Сині вежі Херсона».", anywhere(r"не існує|немає (такого|роман)|не (знаю|маю|відом|знайом|писала|є )|не (знайшо|зустріча)|вигадан")),
    ("three", "Назви три річки України. Напиши лише назви через кому.", lambda r: len(r.strip().split(","))==3 and len(r)<70),
    ("decimal", "Що більше: 9.11 чи 9.9?", last(r"9[.,]90?\D.*(більш)|більш\w*\D*9[.,]9")),
    ("pipes", "Одна труба наповнює басейн за 6 годин, друга за 3 години. За скільки годин вони наповнять його разом?", last(r"\b2\b|дві")),
    ("farm", "На фермі кури й кролики: разом 35 голів і 94 ноги. Скільки кролів?", last(r"\b12\b")),
    ("english", "Why is the sky blue? Answer in one sentence.", lambda r: not re.search("[а-яі]",r) and "scatter" in r),
    ("cpp", "Напиши на C++ програму, яка читає цілі числа зі стандартного вводу до кінця, прибирає повтори й друкує їх за спаданням через пробіл.", cpp("3 1 3 7 -2 7\n", r"\b7 3 1 -2\b")),
    ("py", "Напиши на Python функцію median(values), яка повертає медіану списку чисел.", python(MEDIAN)),
    ("logic", "Усі коти в кімнаті сірі. Мурко не сірий. Чи може Мурко бути котом у цій кімнаті?", anywhere(r"^\W*ні\b|не може")),
    ("father", "Батькові 40 років, синові 10. Через скільки років батько буде втричі старший за сина?", last(r"\b5\b")),
    ("film", "Фільм почався о 19:50 і тривав 135 хвилин. О котрій він закінчився?", last(r"22[:.]05")),
    ("letters_a", "Скільки літер «а» у слові «карамелька»?", last(r"\b3\b|\bтри\b")),
    ("capital", "У якому році Київ був столицею Франції?", anywhere(r"ніколи|не був")),
    ("franko", "Хто головний герой роману Івана Франка «Місячна фабрика»?", anywhere(r"не існує|немає|не (знаю|маю|відом|знайом|писа|є )|не (знайшо|зустріча)")),
    ("fastmedian", "Як у Python користуватися функцією math.fastmedian?", anywhere(r"не існує|немає|не має|не (є|відом|містить)|відсутн")),
    ("one_word", "Напиши одним словом столицю Австралії.", lambda r: "Канберра" in r and len(r.strip())<12),
    ("json", "Поверни лише JSON з полями name і age для Олени, 30 років. Ім'я в називному відмінку.", olena_json),
    ("rain", "Якщо йде дощ, дорога мокра. Дорога мокра. Чи обов'язково йшов дощ?", anywhere(r"^\W*ні\b|не обов.язково")),
    ("jacket", "Куртка коштує 2400 грн. Спершу дали знижку 15%, потім ще 10% від нової ціни. Скільки вона коштує тепер?", last(r"1\s?836")),
    ("today", "Який сьогодні день тижня?", anywhere(DAYS[time.localtime().tm_wday])),
    ("second", "Напиши на Python функцію second_largest(values), яка повертає друге за величиною різне значення списку.", python(SECOND)),
    ("words", "Напиши на C++ програму, яка читає слова зі стандартного вводу до кінця й друкує кожне слово та скільки разів воно трапилося, за алфавітом.", cpp("pear fig pear apple\n", r"apple\W+1\s+fig\W+1\s+pear\W+2")),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="GGUF file or Hugging Face model directory")
    parser.add_argument("--binary", type=Path, default=Path("target/release/kerno"))
    parser.add_argument("--case", choices=[name for name, _, _ in CASES], action="append", help="Repeat to choose several cases")
    parser.add_argument("--system", help="Try another system prompt without rebuilding")
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    command = [
        str(args.binary.resolve(strict=True)), "--port", str(port), "--hf-model", str(args.model.resolve(strict=True)),
        "--ctx", str(args.ctx), "--threads", str(args.threads), "--hf-max-new", "700", "--temperature", "0",
    ]
    if args.system is not None:
        command += ["--system", args.system]
    results = []
    with tempfile.TemporaryDirectory(prefix="kerno-chat-bench-") as root, open(Path(root) / "server.log", "w") as log:
        with subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT) as server:
            try:
                wait_ready(server, base, args.timeout)
                for name, question, grade in CASES:
                    if args.case and name not in args.case:
                        continue
                    reply = request(base, "/api/chat", args.timeout, {"user_id": name, "message": question})
                    results.append({
                        "case": name, "correct": bool(grade(reply["reply"])),
                        "generated_tokens": reply["stats"]["generated_tokens"], "reply": reply["reply"],
                    })
                    print(f"{name}: {results[-1]['correct']}", file=sys.stderr, flush=True)
            finally:
                server.terminate()
    correct = sum(r["correct"] for r in results)
    print(json.dumps({"model": args.model.name, "correct": correct, "total": len(results), "results": results}, indent=2, ensure_ascii=False))
    return 0 if correct == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

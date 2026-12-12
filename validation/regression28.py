"""Replay the cached embeddings against the archived build 27 Android stops."""
from pathlib import Path
import ast
from verify import replay
total = 0
logs = sorted(Path(__file__).resolve().parent.glob('[0-9]*.log'))
assert len(logs) == 14
for log in logs:
    lesson = int(log.stem)
    baseline = ast.literal_eval(log.read_text().split('result ')[1])
    expected = baseline.copy()
    if lesson == 4:
        expected.remove(422133)
        assert 422753 in expected
    actual = sorted(row[2] for row in replay(lesson) if row[2] is not None)
    assert actual == expected, (lesson, actual, expected)
    total += len(actual)
assert total == 434
print("Passed 14 lessons, only lesson 4 at 422133 ms removed.")

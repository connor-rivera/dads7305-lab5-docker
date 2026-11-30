"""Check a running server end to end. Standard library only.

Exits 0 if every check passes, 1 otherwise.
"""
import json
import os
import sys
import urllib.error
import urllib.request

BASE_URL = os.environ.get("BASE_URL", "http://localhost:8081")

# (measurements in cm, expected species)
CASES = [
    ([5.1, 3.5, 1.4, 0.2], "Setosa"),
    ([5.9, 2.8, 4.3, 1.3], "Versicolor"),
    ([6.3, 3.3, 6.0, 2.5], "Virginica"),
]
NAMES = ["sepal_length", "sepal_width",
         "petal_length", "petal_width"]


def call(path, body=None):
    """Return (status code, parsed JSON)."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE_URL + path, data=data,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def main():
    failures = 0

    def check(ok, label):
        nonlocal failures
        print(("PASS " if ok else "FAIL ") + label)
        failures += not ok

    status, body = call("/health")
    check(status == 200 and body.get("status") == "ok",
          "GET /health")

    for values, expected in CASES:
        status, body = call("/predict", dict(zip(NAMES, values)))
        got = body.get("predicted_class")
        check(status == 200 and got == expected,
              f"predict {expected} (got {got})")

    status, body = call("/predict", {"sepal_length": 5.1})
    check(status == 400, "missing fields -> 400")

    print(f"{failures} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

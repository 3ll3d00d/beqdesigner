'''
Prints true if any of the changed paths on stdin (one a line) needs test.yaml's jobs, else false.

The list is the one test.yaml filters pushes by; test_ci_workflows.py keeps the two the same.
'''
import sys

PATHS = (
    'src/main/python/**',
    'src/main/web/**',
    'src/test/**',
    'docs/schema/service.openapi.json',
    'uv.lock',
    'pyproject.toml',
    'docker/**',
    '.dockerignore',
    '.github/workflows/**',
    '.github/scripts/**',
)


def needs_tests(changed):
    return any(path.startswith(p[:-2]) if p.endswith('/**') else path == p for path in changed for p in PATHS)


if __name__ == '__main__':
    print(str(needs_tests(line.strip() for line in sys.stdin)).lower())

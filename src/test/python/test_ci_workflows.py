'''
Dependabot auto-merge needs an event GitHub allows, and one status that reports on every pull request.
'''
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / '.github' / 'scripts' / 'needs_tests.py'


def _workflow(name):
    # BaseLoader: yaml 1.1 reads the key `on` as True
    return yaml.load((ROOT / '.github' / 'workflows' / name).read_text(encoding='utf-8'), Loader=yaml.BaseLoader)


def _needs_tests(*paths):
    return subprocess.run([sys.executable, str(SCRIPT)], input='\n'.join(paths), capture_output=True, text=True,
                          check=True).stdout.strip()


def test_auto_merge_does_not_use_the_event_github_blocks():
    workflow = _workflow('dependabot-auto-merge.yaml')
    assert workflow['on'] == 'pull_request'
    assert workflow['jobs']['auto-merge']['if'] == "github.event.pull_request.user.login == 'dependabot[bot]'"


def test_the_tests_workflow_runs_on_every_pull_request():
    assert 'paths' not in _workflow('test.yaml')['on']['pull_request']


def test_a_pull_request_needs_the_tests_for_the_paths_a_push_does():
    namespace = {'__name__': 'needs_tests'}
    exec(SCRIPT.read_text(encoding='utf-8'), namespace)
    assert list(namespace['PATHS']) == _workflow('test.yaml')['on']['push']['paths']


@pytest.mark.parametrize('paths, expected', [
    (['uv.lock'], 'true'),
    (['readme.md', 'src/main/web/package.json'], 'true'),
    (['.github/workflows/test.yaml'], 'true'),
    (['readme.md', 'docs/index.md'], 'false'),
    (['docs/uv.lock', 'src/main/xml/a.xml'], 'false'),
    ([], 'false'),
])
def test_which_paths_need_the_tests(paths, expected):
    assert _needs_tests(*paths) == expected


def test_the_required_check_covers_every_other_job():
    jobs = _workflow('test.yaml')['jobs']
    required = jobs.pop('required_checks')
    assert required['name'] == 'Required checks'   # the name branch protection requires
    assert required['if'] == 'always()'            # a skipped required check would count as passed
    assert sorted(required['needs']) == sorted(jobs)
    for name in set(jobs) - {'changes'}:
        assert jobs[name]['if'] == "needs.changes.outputs.tests == 'true'"
        assert f'needs.{name}.result' in required['steps'][0]['env']['RESULTS']


@pytest.mark.skipif(os.name == 'nt' or shutil.which('bash') is None, reason='runs the step in bash')
@pytest.mark.parametrize('changes, tests, results, passes', [
    ('success', 'true', 'success success success', True),
    ('success', 'false', 'skipped skipped skipped', True),
    ('success', 'true', 'success failure success', False),
    ('success', 'true', 'success success cancelled', False),
    ('success', 'true', 'skipped skipped skipped', False),
    ('failure', '', 'skipped skipped skipped', False),
])
def test_the_required_check_passes_only_if_the_tests_did_or_were_not_needed(changes, tests, results, passes):
    step = _workflow('test.yaml')['jobs']['required_checks']['steps'][0]['run']
    env = {**os.environ, 'CHANGES': changes, 'TESTS': tests, 'RESULTS': results}
    assert (subprocess.run(['bash', '-e', '-c', step], env=env, capture_output=True).returncode == 0) is passes

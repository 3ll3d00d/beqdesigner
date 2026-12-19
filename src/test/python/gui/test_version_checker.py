'''
The startup version check and the release notes dialog, over canned GitHub responses (no network).
'''
import pytest
import requests

import model.checker as checker
from model.checker import ISSUES_API, RELEASE_API, ReleaseNotesDialog, VersionChecker

ALPHAS = [f'2.2.0-alpha.{i}' for i in range(37, 0, -1)]


def _release(tag, draft=False, assets=()):
    return {'tag_name': tag, 'html_url': f'https://example.com/{tag}', 'body': f'notes for {tag}', 'draft': draft,
            'published_at': '2026-12-01T00:00:00Z',
            'assets': [{'name': a, 'browser_download_url': f'https://example.com/{a}'} for a in assets]}


class _Response:
    def __init__(self, body, next_url=None, status=200):
        self.status_code = status
        self.links = {'next': {'url': next_url}} if next_url else {}
        self.__body = body

    def json(self):
        return self.__body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


@pytest.fixture
def github(monkeypatch):
    ''' Serves the pages it is given as GitHub does, each linking to the next; a page may be an exception to raise. '''
    def serve(*pages):
        def get(url, params=None, timeout=None):
            assert timeout, 'a request with no timeout can hang for ever'
            if url == ISSUES_API:
                return _Response([])
            number = int(url.partition('?page=')[2] or 1)
            page = pages[number - 1]
            if isinstance(page, Exception):
                raise page
            if isinstance(page, int):
                return _Response([], status=page)
            return _Response(page, next_url=f'{RELEASE_API}?page={number + 1}' if number < len(pages) else None)

        monkeypatch.setattr(checker.requests, 'get', get)
    return serve


def _check(current, beta=False, signal_anyway=False):
    ''' The tags offered (None if the user is not told of any) and the errors shown. '''
    offered, errors = [], []
    VersionChecker(beta, lambda versions, issues: offered.append([v['tag'] for v in versions]), errors.append, current,
                   signal_anyway=signal_anyway).run()
    assert len(offered) + len(errors) <= 1, 'the user is told one thing'
    return (offered[0] if offered else None), errors


def test_a_stable_release_behind_pages_of_alphas_is_found(qtbot, github):
    ''' #578: the first page was all alphas, which was reported as a failure to contact GitHub. '''
    github([_release(t) for t in ALPHAS[:30]], [_release(t) for t in ALPHAS[30:]] + [_release('2.1.5'), _release('2.1.4')])
    assert _check('2.1.5') == (None, [])
    assert _check('2.1.4') == (['2.1.5', '2.1.4'], [])


def test_releases_are_sorted_by_version_across_pages_without_drafts(qtbot, github):
    github([_release('2.1.4'), _release('2.3.0', draft=True)], [_release('2.2.0-alpha.9'), _release('2.2.0-alpha.10')])
    assert _check('2.1.4', beta=True) == (['2.2.0-alpha.10', '2.2.0-alpha.9', '2.1.4'], [])


@pytest.mark.parametrize('current, beta, told', [
    ('2.2.0-alpha.37', True, False),
    ('2.2.0-alpha.36', True, True),
    ('2.2.0-alpha.37', False, False),               # not offered 2.1.5, a downgrade
    ('2.2.0-alpha.37-5-gd770e80', True, False),     # from source, past the latest tag
    ('2.2.0-alpha.35-3-gd770e80-dirty', True, True),
    ('2.1.5-dirty', False, False),
    ('0.0.0-alpha.1', False, True),                 # model.version.DEFAULT_VERSION
    ('abc1234', False, True),                       # a CI build's version is its commit sha
    ('1234567', False, True),
])
def test_only_a_later_release_is_offered(qtbot, github, current, beta, told):
    github([_release(t) for t in ALPHAS] + [_release('2.1.5')])
    offered, errors = _check(current, beta=beta)
    assert (offered is not None) is told
    assert errors == []


def test_no_eligible_release_is_only_mentioned_when_asked(qtbot, github):
    github([_release(t) for t in ALPHAS])
    assert _check('2.1.5') == (None, [])
    offered, errors = _check('2.1.5', signal_anyway=True)
    assert offered is None
    assert 'No release matches' in errors[0]


def test_the_release_notes_are_shown_for_the_latest_version_when_asked(qtbot, github):
    github([_release('2.1.5')])
    assert _check('2.1.5', signal_anyway=True) == (['2.1.5'], [])


@pytest.mark.parametrize('page', [403, requests.ConnectionError('offline'), requests.Timeout('slow')])
def test_a_failed_request_is_reported_once(qtbot, github, page):
    github([_release('2.1.5')], page)
    offered, errors = _check('2.1.4')
    assert offered is None
    assert 'Unable to contact Github' in errors[0]


def test_a_release_that_cannot_be_read_is_not_called_a_connection_failure(qtbot, github):
    github([{'draft': False}])
    offered, errors = _check('2.1.4')
    assert offered is None
    assert 'Unable to process' in errors[0]


def _dialog(qtbot, current, *releases):
    versions = [VersionChecker._VersionChecker__convert(r, current) for r in releases]
    dialog = ReleaseNotesDialog(None, versions, {})
    qtbot.addWidget(dialog)
    return dialog


def test_the_dialog_only_announces_a_later_release(qtbot):
    assert _dialog(qtbot, '2.1.4', _release('2.1.5')).message.text() == '2.1.5 is out, grab it while it is fresh!'
    older = _dialog(qtbot, '2.2.0-alpha.37', _release('2.1.5'))
    assert older.message.text() == ''
    assert older.windowTitle() == 'Release Notes'


ASSETS = {
    'Windows': ['beqdesigner_2022Server.exe', 'beqdesigner_2025Server.exe'],
    'Darwin': ['beqdesigner.app.zip_macos_15.8.2', 'beqdesigner.app.zip_macos_26.6.2'],
    'Linux': ['beqdesigner_ubuntu_22.04_Jammy.Jellyfish', 'beqdesigner_ubuntu_26.04_Resolute.Raccoon'],
}


@pytest.mark.parametrize('system', list(ASSETS))
def test_the_notes_link_every_download_for_this_platform_and_no_other(qtbot, monkeypatch, system):
    monkeypatch.setattr(checker.platform, 'system', lambda: system)
    dialog = _dialog(qtbot, '2.1.4', _release('2.1.5', assets=sum(ASSETS.values(), [])))
    html = dialog.releaseNotes.toHtml()
    for platform, names in ASSETS.items():
        for name in names:
            assert (f'https://example.com/{name}' in html) is (platform == system)


@pytest.mark.parametrize('names, expected', [
    (ASSETS['Windows'], ['Y', 'N', 'N']),
    (ASSETS['Darwin'], ['N', 'Y', 'N']),
    (['beqdesigner.app.zip'], ['N', 'Y', 'N']),   # as older releases named it
    (ASSETS['Linux'], ['N', 'N', 'Y']),
    ([], ['N', 'N', 'N']),
])
def test_the_table_says_which_platforms_have_a_download(qtbot, names, expected):
    dialog = _dialog(qtbot, '2.1.4', _release('2.1.5', assets=names))
    model = dialog.versionTable.model()
    assert [model.data(model.index(0, c), checker.Qt.ItemDataRole.DisplayRole) for c in (2, 3, 4)] == expected

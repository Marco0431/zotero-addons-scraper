"""Retention policy and parallel lookups used by a catalog run."""

import json
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock, patch

from zotero_scraper.clients.github import GitHubClient
from zotero_scraper.config.settings import GitHubConfig
from zotero_scraper.services.publisher import PublisherService


def response(data, next_page=False):
    result = Mock()
    result.json.return_value = data
    result.links = {"next": {}} if next_page else {}
    return result


def snapshot(release_id, tag, *, marked=True, complete=True, **kwargs):
    names = ["addon_infos.json", "addon_infos_7.json"]
    body = "publish addon_infos.json"
    if marked:
        body += f"\n<!-- zotero-scraper-files: {json.dumps(names)} -->"
    return dict(
        id=release_id,
        tag_name=tag,
        name=tag,
        body=body,
        assets=[
            dict(name=n, state="uploaded", size=2)
            for n in (names if complete else names[:1])
        ],
        **kwargs,
    )


def test_cleanup_only_prunes_confirmed_catalogs_after_collecting_all_pages():
    client = GitHubClient(GitHubConfig())
    tags = ["v1.9", "v1.10", "v1.11", "9999999999", "10000000000", "1111111111"]
    rows = [snapshot(i, tag) for i, tag in enumerate(tags, 1)]
    rows.extend(
        [
            snapshot(7, "19000000000", marked=False),
            snapshot(8, "19000000001", complete=False),
            snapshot(9, "19000000002", draft=True),
            snapshot(10, "19000000003", prerelease=True),
        ]
    )
    client.get = Mock(side_effect=[response(rows[:4], True), response(rows[4:])])
    client.delete = Mock(return_value=Mock(status_code=204))
    client.delete_old_releases("owner", "repo", keep_count=2)
    client.delete_old_tags("owner", "repo", keep_count=2)
    client.delete_old_tags("owner", "repo", keep_count=2)
    assert [
        call.args[0].split("/repo/")[1] for call in client.delete.call_args_list
    ] == [
        "releases/6",
        "git/refs/tags/1111111111",
    ]


def test_failed_release_deletion_preserves_its_tag():
    client = GitHubClient(GitHubConfig())
    client.get = Mock(return_value=response([snapshot(1, "1700000000")]))
    client.delete = Mock(side_effect=RuntimeError("permission denied"))
    client.delete_old_releases("owner", "repo", keep_count=0)
    client.delete_old_tags("owner", "repo", keep_count=0)
    assert len(client.delete.call_args_list) == 1
    assert client.delete.call_args.args[0].endswith("/releases/1")


def test_two_interrupted_uploads_between_successes_keep_the_three_good_releases(
    tmp_path,
):
    client = GitHubClient(GitHubConfig(repository="owner/repo"))
    publisher = PublisherService(client, client.config)
    files = [tmp_path / "addon_infos.json", tmp_path / "addon_infos_7.json"]
    for file in files:
        file.write_text("[]")
    releases = {}
    tags = {"v1.11", "1500000000"}
    complete = True

    def request(method, url, **kwargs):
        path = url.split("/repo/", 1)[1]
        if method == "POST" and path == "releases":
            draft = kwargs["json"]
            assert draft["draft"] is True
            release_id = int(draft["tag_name"])
            releases[release_id] = dict(draft, id=release_id, assets=[])
            return Mock(status_code=201, json=lambda: {"id": release_id})
        if method == "GET" and path == "releases":
            return response(list(releases.values()))
        release_id = int(path.split("/")[1])
        entry = releases[release_id]
        if method == "POST":
            filename = path.split("name=")[1]
            assert entry["draft"]
            if not complete and filename == files[1].name:
                return Mock(status_code=503, text="upload interrupted")
            entry["assets"].append(dict(name=filename, state="uploaded", size=2))
            return Mock(status_code=201)
        if method == "PATCH":
            assert {a["name"] for a in entry["assets"]} == {f.name for f in files}
            entry.update(kwargs["json"])
            tags.add(entry["tag_name"])
            return Mock(status_code=200, json=lambda: entry)
        if method == "GET":
            return response(entry)
        assert method == "DELETE" and entry["draft"]
        del releases[release_id]
        return Mock(status_code=204)

    client._request = Mock(side_effect=request)
    for i, complete in enumerate((True, True, False, False, True)):
        with patch(
            "zotero_scraper.clients.github.time.time", return_value=1700000000 + i
        ):
            assert publisher.publish(files[0], files[1:]) is complete
    assert set(releases) == {1700000000, 1700000001, 1700000004}
    assert all(not entry["draft"] for entry in releases.values())
    assert tags == {"v1.11", "1500000000", "1700000000", "1700000001", "1700000004"}


def test_does_not_prune_when_final_publish_is_unconfirmed(tmp_path):
    client = Mock()
    client.publish_draft_release.return_value = False
    catalog = tmp_path / "addons.json"
    catalog.write_text("[]")
    publisher = PublisherService(client, GitHubConfig(repository="owner/repo"))
    assert not publisher.publish(catalog)
    client.discard_draft_release.assert_not_called()
    client.delete_old_releases.assert_not_called()
    client.delete_old_tags.assert_not_called()


def test_parallel_plugin_lookups_share_an_owner_request_until_next_run():
    client = GitHubClient(GitHubConfig())
    started = Event()
    finish = Event()
    start_together = Barrier(5)

    def request(*args, **kwargs):
        started.set()
        assert finish.wait(5)
        return response({"name": "Owner", "html_url": "https://example.test/owner"})

    def lookup(i):
        start_together.wait(timeout=5)
        return client.get_user("Owner" if i % 2 else "owner")

    client.get = Mock(side_effect=request)
    with ThreadPoolExecutor(max_workers=5) as pool:
        pending = [pool.submit(lookup, i) for i in range(5)]
        assert started.wait(5)
        finish.set()
        assert all(item.result().name == "Owner" for item in pending)
    assert client.get.call_count == 1
    client.clear_user_cache()
    client.get_user("owner")
    assert client.get.call_count == 2


def test_concurrent_failed_lookup_is_shared_and_a_later_call_retries():
    client = GitHubClient(GitHubConfig())
    fetching, joined = Event(), Event()
    future_result = Future.result

    def wait_for_request(future):
        joined.set()
        return future_result(future, timeout=5)

    def timeout_then_success(*args, **kwargs):
        if not fetching.is_set():
            fetching.set()
            assert joined.wait(5)
            raise TimeoutError("temporary")
        return response({"name": "Owner"})

    client.get = Mock(side_effect=timeout_then_success)
    with ThreadPoolExecutor(max_workers=2) as pool:
        with patch.object(Future, "result", wait_for_request):
            first = pool.submit(client.get_user, "Owner")
            assert fetching.wait(5)
            second = pool.submit(client.get_user, "owner")
            assert joined.wait(5)
        assert first.result(timeout=5) is second.result(timeout=5) is None
    assert client.get.call_count == 1
    assert client.get_user("owner").name == "Owner"
    assert client.get_user("OWNER").name == "Owner"
    assert client.get.call_count == 2

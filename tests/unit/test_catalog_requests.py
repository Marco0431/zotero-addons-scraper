"""Retention policy and parallel lookups used by a catalog run."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock

from zotero_scraper.clients.github import GitHubClient
from zotero_scraper.config.settings import GitHubConfig
from zotero_scraper.services.publisher import PublisherService


def response(data, next_page=False):
    result = Mock()
    result.json.return_value = data
    result.links = {"next": {}} if next_page else {}
    return result


def test_cleanup_only_prunes_catalog_snapshots_and_collects_all_pages():
    client = GitHubClient(GitHubConfig())
    names = ["v1.9", "v1.10", "v1.11", "9999999999", "10000000000", "1111111111"]
    releases = [dict(id=i, tag_name=n) for i, n in enumerate(names, 1)]
    tags = [dict(name=n) for n in names]
    client.get = Mock(
        side_effect=[
            response(releases[:4], True),
            response(releases[4:]),
            response(tags[:4], True),
            response(tags[4:]),
        ]
    )
    client.delete = Mock()
    client.delete.return_value.status_code = 204
    client.delete_old_releases("owner", "repo", keep_count=2)
    client.delete_old_tags("owner", "repo", keep_count=2)
    assert [
        call.args[0].split("/repo/")[1] for call in client.delete.call_args_list
    ] == [
        "releases/6",
        "git/refs/tags/1111111111",
    ]


def test_does_not_prune_on_partial_catalog_upload(tmp_path):
    client = Mock()
    client.upload_release_asset.return_value = False
    catalog = tmp_path / "addons.json"
    catalog.write_text("[]")
    publisher = PublisherService(client, GitHubConfig(repository="owner/repo"))
    assert not publisher.publish(catalog)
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

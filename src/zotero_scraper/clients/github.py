"""GitHub API client."""

import json
import time
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from threading import Lock
from typing import Any, Optional

from ..config.constants import GitHubAPI
from ..config.settings import GitHubConfig
from ..utils.logging import get_logger
from .base import BaseHTTPClient

logger = get_logger("clients.github")


def _catalog_timestamp(tag: str) -> bool:
    return len(tag) >= 10 and tag.isascii() and tag.isdigit()


_CATALOG_FILES = "<!-- zotero-scraper-files: "


def _complete_catalog(release: dict) -> bool:
    tag = release.get("tag_name", "")
    if (
        not _catalog_timestamp(tag)
        or release.get("name") != tag
        or release.get("draft")
        or release.get("prerelease")
    ):
        return False
    lines = (release.get("body") or "").splitlines()
    if "publish addon_infos.json" not in lines:
        return False

    # Older publications did not declare their planned files. A partial upload
    # can look identical to an older valid schema, so preserve both.
    marker = lines[-1]
    if not marker.startswith(_CATALOG_FILES) or not marker.endswith(" -->"):
        return False
    try:
        names = json.loads(marker.removeprefix(_CATALOG_FILES).removesuffix(" -->"))
    except ValueError:
        return False
    if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
        return False
    required = set(names)
    uploaded = {
        a.get("name")
        for a in release.get("assets", [])
        if a.get("state") == "uploaded" and a.get("size", 0) > 0
    }
    return bool(required) and required <= uploaded


@dataclass
class UserInfo:
    """GitHub user information."""

    name: str
    html_url: str
    avatar_url: Optional[str] = None


@dataclass
class RepoInfo:
    """GitHub repository information."""

    description: Optional[str]
    stargazers_count: int


@dataclass
class ReleaseAsset:
    """GitHub release asset information."""

    id: int
    name: str
    browser_download_url: str
    content_type: str
    updated_at: str


@dataclass
class ReleaseInfo:
    """GitHub release information."""

    tag_name: str
    prerelease: bool
    published_at: str
    assets: list[ReleaseAsset]


class GitHubClient(BaseHTTPClient):
    """GitHub API client with typed responses."""

    def __init__(self, config: GitHubConfig):
        """Initialize GitHub client.

        Args:
            config: GitHub configuration.
        """
        super().__init__(
            timeout=config.timeout,
            max_retries=config.max_retries,
            backoff_factor=config.retry_delay,
        )
        self.config = config
        self._headers = self._build_headers()
        self._removed_catalog_tags: dict[tuple[str, str, int], list[str]] = {}
        self._user_lock = Lock()
        self._user_requests: dict[str, Future[Optional[UserInfo]]] = {}

    def _build_headers(self) -> dict[str, str]:
        """Build request headers."""
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": self.config.api_version,
        }
        if self.config.token:
            headers["Authorization"] = f"token {self.config.token}"
        return headers

    def clear_user_cache(self) -> None:
        with self._user_lock:
            self._user_requests.clear()

    def get_user(self, username: str) -> Optional[UserInfo]:
        """Get user information.

        Args:
            username: GitHub username.

        Returns:
            UserInfo or None if failed.
        """
        owner = username.casefold()
        with self._user_lock:
            pending = self._user_requests.get(owner)
            if pending is None:
                pending = Future()
                self._user_requests[owner] = pending
                fetch = True
            else:
                fetch = False
        if not fetch:
            return pending.result()
        user = None
        try:
            response = self.get(GitHubAPI.user(username), headers=self._headers)
            data = response.json()
            user = UserInfo(
                name=data.get("name") or username,
                html_url=data.get("html_url", ""),
                avatar_url=data.get("avatar_url"),
            )
        except Exception as e:
            logger.warning(f"Failed to get user {username}: {e}")
        finally:
            with self._user_lock:
                pending.set_result(user)
                if user is None and self._user_requests.get(owner) is pending:
                    del self._user_requests[owner]
        return user

    def get_repo(self, owner: str, repo: str) -> Optional[RepoInfo]:
        """Get repository information.

        Args:
            owner: Repository owner.
            repo: Repository name.

        Returns:
            RepoInfo or None if failed.
        """
        url = GitHubAPI.repo(owner, repo)
        try:
            response = self.get(url, headers=self._headers)
            data = response.json()
            return RepoInfo(
                description=data.get("description"),
                stargazers_count=data.get("stargazers_count", 0),
            )
        except Exception as e:
            logger.warning(f"Failed to get repo {owner}/{repo}: {e}")
            return None

    def get_releases(
        self, owner: str, repo: str, per_page: int = 100
    ) -> Optional[list[dict[str, Any]]]:
        """Get releases for a repository (first page only).

        Args:
            owner: Repository owner.
            repo: Repository name.
            per_page: Number of releases to fetch (max 100).

        Returns:
            List of release data dictionaries, an empty list when none exist,
            or None when the request or response validation fails.
        """
        url = GitHubAPI.releases(owner, repo)
        try:
            response = self.get(
                url,
                headers=self._headers,
                params={"per_page": per_page},
            )
            data: Any = response.json()
            if not isinstance(data, list):
                logger.warning(f"Invalid release response for {owner}/{repo}")
                return None

            releases: list[dict[str, Any]] = []
            for release in data:
                if not isinstance(release, dict):
                    logger.warning(f"Invalid release response for {owner}/{repo}")
                    return None
                tag = release.get("tag_name")
                if not isinstance(tag, str) or not tag:
                    logger.warning(f"Invalid release response for {owner}/{repo}")
                    return None
                assets = release.get("assets")
                if not isinstance(assets, list) or any(
                    not isinstance(asset, dict)
                    or type(asset.get("id")) is not int
                    or not isinstance(asset.get("name"), str)
                    or not isinstance(asset.get("browser_download_url"), str)
                    or not isinstance(asset.get("content_type"), str)
                    or not isinstance(asset.get("updated_at"), str)
                    for asset in assets
                ):
                    logger.warning(
                        f"Invalid release assets for {owner}/{repo}@{tag}"
                    )
                    return None
                releases.append(release)
            return releases
        except Exception as e:
            logger.warning(f"Failed to get releases for {owner}/{repo}: {e}")
            return None

    def release_exists(self, owner: str, repo: str, tag: str) -> Optional[bool]:
        """Return whether a release tag exists, preserving failures as unknown.

        A confirmed 404 means the release can be safely removed from the
        persistent cache. Other failures must not cause cache deletion.
        """
        url = GitHubAPI.release_by_tag(owner, repo, tag)
        try:
            response = self.get(
                url,
                headers=self._headers,
                allowed_status_codes={404},
            )
            return response.status_code != 404
        except Exception as e:
            logger.warning(f"Failed to check release {owner}/{repo}@{tag}: {e}")
            return None

    def get_release(
        self, owner: str, repo: str, tag: str
    ) -> Optional[ReleaseInfo]:
        """Get release by tag.

        Args:
            owner: Repository owner.
            repo: Repository name.
            tag: Tag name ("latest", "pre", or specific tag).

        Returns:
            ReleaseInfo or None if not found.
        """
        try:
            if tag == "latest":
                url = GitHubAPI.release_latest(owner, repo)
                response = self.get(url, headers=self._headers)
                data = response.json()
            elif tag == "pre":
                # Find first prerelease
                releases = self.get_releases(owner, repo)
                prereleases = [r for r in releases or [] if r.get("prerelease")]
                if not prereleases:
                    return None
                data = prereleases[0]
            else:
                url = GitHubAPI.release_by_tag(owner, repo, tag)
                response = self.get(url, headers=self._headers)
                data = response.json()

            assets = [
                ReleaseAsset(
                    id=a["id"],
                    name=a["name"],
                    browser_download_url=a["browser_download_url"],
                    content_type=a.get("content_type", ""),
                    updated_at=a.get("updated_at", ""),
                )
                for a in data.get("assets", [])
            ]

            return ReleaseInfo(
                tag_name=data.get("tag_name", tag),
                prerelease=data.get("prerelease", False),
                published_at=data.get("published_at", ""),
                assets=assets,
            )
        except Exception as e:
            logger.warning(f"Failed to get release {owner}/{repo}@{tag}: {e}")
            return None

    def create_release(
        self,
        owner: str,
        repo: str,
        tag_name: Optional[str] = None,
        target_commitish: str = "publish",
        *,
        draft: bool = False,
        asset_names: tuple[str, ...] = (),
    ) -> Optional[int]:
        """Create a new release.

        Args:
            owner: Repository owner.
            repo: Repository name.
            tag_name: Tag name (defaults to current timestamp).
            target_commitish: Target branch/commit.

        Returns:
            Release ID or None if failed.
        """
        url = GitHubAPI.releases(owner, repo)
        cur_time = int(time.time())
        tag = tag_name or str(cur_time)

        payload = {
            "tag_name": tag,
            "target_commitish": target_commitish,
            "name": tag,
            "body": (
                f"![](https://img.shields.io/github/downloads/{owner}/{repo}"
                f"/{tag}/total?label=downloads)\npublish addon_infos.json"
            ),
            "draft": draft,
            "prerelease": False,
            "generate_release_notes": False,
        }

        if asset_names:
            payload["body"] += (
                f"\n{_CATALOG_FILES}{json.dumps(sorted(asset_names))} -->"
            )

        try:
            response = self.post(url, headers=self._headers, json=payload)
            if response.status_code == 201:
                release_id = response.json().get("id")
                logger.info(f"Created release {tag} with ID {release_id}")
                return release_id
            logger.error(f"Create release failed: {response.status_code}")
            return None
        except Exception as e:
            logger.error(f"Create release failed: {e}")
            return None

    def publish_draft_release(self, owner: str, repo: str, release_id: int) -> bool:
        url = f"{GitHubAPI.releases(owner, repo)}/{release_id}"
        try:
            response = self._request(
                "PATCH", url, headers=self._headers, json={"draft": False}
            )
            return response.status_code == 200 and response.json().get("draft") is False
        except Exception as exc:
            logger.error(f"Could not publish catalog draft {release_id}: {exc}")
            return False

    def discard_draft_release(self, owner: str, repo: str, release_id: int) -> None:
        url = f"{GitHubAPI.releases(owner, repo)}/{release_id}"
        try:
            if self.get(url, headers=self._headers).json().get("draft") is True:
                self.delete(url, headers=self._headers)
        except Exception as exc:
            logger.warning(f"Could not discard catalog draft {release_id}: {exc}")

    def upload_release_asset(
        self,
        owner: str,
        repo: str,
        release_id: int,
        filename: str,
        filepath: str,
    ) -> bool:
        """Upload asset to release.

        Args:
            owner: Repository owner.
            repo: Repository name.
            release_id: Release ID.
            filename: Asset filename.
            filepath: Local file path.

        Returns:
            True if successful.
        """
        url = GitHubAPI.upload_asset(owner, repo, release_id, filename)
        headers = {**self._headers, "Content-Type": "application/octet-stream"}

        try:
            with open(filepath, "rb") as f:
                response = self.post(url, headers=headers, data=f)
            if response.status_code == 201:
                logger.info(f"Uploaded asset {filename}")
                return True
            logger.error(f"Upload asset failed: {response.status_code}")
            return False
        except Exception as e:
            logger.error(f"Upload asset failed: {e}")
            return False

    def create_issue(
        self,
        owner: str,
        repo: str,
        title: str,
        body: str,
        check_duplicate_id: Optional[str] = None,
    ) -> bool:
        """Create an issue with optional duplicate check.

        Args:
            owner: Repository owner.
            repo: Repository name.
            title: Issue title.
            body: Issue body.
            check_duplicate_id: Optional ID to check for duplicates.

        Returns:
            True if created (or skipped as duplicate).
        """
        if check_duplicate_id:
            body = f"{body}\n----{check_duplicate_id}"
            if self._issue_exists(owner, repo, check_duplicate_id):
                logger.debug(f"Issue already exists: {check_duplicate_id}")
                return True

        url = GitHubAPI.issues(owner, repo)
        try:
            response = self.post(
                url,
                headers=self._headers,
                json={"title": title, "body": body},
            )
            if response.status_code == 201:
                issue_url = response.json().get("html_url")
                logger.info(f"Issue created: {issue_url}")
                return True
            logger.error(f"Create issue failed: {response.status_code}")
            return False
        except Exception as e:
            logger.error(f"Create issue failed: {e}")
            return False

    def _issue_exists(self, owner: str, repo: str, check_id: str) -> bool:
        """Check if an issue with given ID already exists."""
        url = GitHubAPI.issues(owner, repo)
        try:
            since = (datetime.now(UTC) - timedelta(days=10)).isoformat() + "Z"
            response = self.get(
                url,
                headers=self._headers,
                params={"state": "open", "since": since, "per_page": 100},
            )
            issues = response.json()
            return any(
                issue.get("body", "").endswith(f"----{check_id}")
                for issue in issues
            )
        except Exception:
            return False

    def _list_for_cleanup(self, url: str) -> list[dict]:
        entries = []
        page = 1
        while True:
            response = self.get(
                url, headers=self._headers, params={"per_page": 100, "page": page}
            )
            response.raise_for_status()
            entries.extend(response.json())
            if "next" not in response.links:
                return entries
            page += 1

    def delete_old_releases(self, owner: str, repo: str, keep_count: int = 2) -> None:
        """Remove old complete catalog releases, recording which tags are now unowned."""
        if keep_count < 0:
            raise ValueError("keep_count must be nonnegative")
        removed = []
        self._removed_catalog_tags[owner, repo, keep_count] = removed
        url = GitHubAPI.releases(owner, repo)
        try:
            releases = [r for r in self._list_for_cleanup(url) if _complete_catalog(r)]
            releases.sort(key=lambda r: int(r["tag_name"]), reverse=True)
        except Exception as exc:
            logger.warning(f"Could not enumerate catalog releases: {exc}")
            return
        for release in releases[keep_count:]:
            tag = release["tag_name"]
            try:
                if (
                    self.delete(
                        f"{url}/{release['id']}", headers=self._headers
                    ).status_code
                    == 204
                ):
                    removed.append(tag)
                    logger.info(f"Deleted catalog release: {tag}")
            except Exception as exc:
                logger.warning(f"Could not delete catalog release {tag}: {exc}")

    def delete_old_tags(self, owner: str, repo: str, keep_count: int = 2) -> None:
        """Remove only tags whose corresponding catalog release this client just deleted."""
        url = GitHubAPI.tags(owner, repo)
        for tag in self._removed_catalog_tags.pop((owner, repo, keep_count), []):
            try:
                if (
                    self.delete(f"{url}/{tag}", headers=self._headers).status_code
                    == 204
                ):
                    logger.info(f"Deleted catalog tag: {tag}")
            except Exception as exc:
                logger.warning(f"Could not delete catalog tag {tag}: {exc}")

    def delete_old_caches(self, owner: str, repo: str, keep_count: int = 2) -> None:
        """Delete old action caches.

        Args:
            owner: Repository owner.
            repo: Repository name.
            keep_count: Number of caches to keep.
        """
        url = GitHubAPI.caches(owner, repo)
        try:
            response = self.get(
                url,
                headers=self._headers,
                params={
                    "per_page": 100,
                    "sort": "last_accessed_at",
                    "direction": "desc",
                },
            )
            data = response.json()
            if data.get("total_count", 0) <= keep_count:
                return

            for cache in data.get("actions_caches", [])[keep_count:]:
                cache_id = cache.get("id")
                cache_key = cache.get("key")
                if cache_id:
                    delete_url = f"{url}/{cache_id}"
                    try:
                        resp = self.delete(delete_url, headers=self._headers)
                        if resp.status_code == 204:
                            logger.info(f"Deleted cache: {cache_key}")
                        else:
                            logger.warning(
                                f"Failed to delete cache {cache_key}: {resp.text}"
                            )
                    except Exception as e:
                        logger.warning(f"Failed to delete cache {cache_key}: {e}")
        except Exception as e:
            logger.error(f"Delete old caches failed: {e}")

    def get_rate_limit(self) -> Optional[dict[str, Any]]:
        """Get current rate limit status.

        Returns:
            Rate limit info or None if failed.
        """
        try:
            response = self.get(GitHubAPI.rate_limit(), headers=self._headers)
            rate = response.json().get("rate")
            logger.info(f"Rate limit: {rate}")
            return rate
        except Exception as e:
            logger.error(f"Get rate limit failed: {e}")
            return None

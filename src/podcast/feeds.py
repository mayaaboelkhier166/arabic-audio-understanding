"""
RSS Feed Auto-Ingest Module.

Monitors RSS/Atom feeds for new Arabic podcast episodes and automatically
submits them for processing through the podcast pipeline.

Pipeline:
  Feed URL → Parse RSS → Filter new episodes → Download audio →
  Submit to PodcastSummarizer → Store results
"""

import hashlib
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


@dataclass
class FeedEpisode:
    """A single episode discovered from an RSS feed."""

    title: str
    audio_url: str
    publish_date: str = ""
    description: str = ""
    duration_seconds: float = 0.0
    episode_guid: str = ""
    feed_url: str = ""
    language: str = "ar"


@dataclass
class FeedConfig:
    """Configuration for a single RSS feed subscription."""

    url: str
    name: str = ""
    poll_interval_minutes: int = 60
    max_episodes_per_poll: int = 5
    language_filter: str = "ar"
    min_duration_seconds: float = 60.0  # skip very short clips
    enabled: bool = True


@dataclass
class FeedIngestResult:
    """Result from a single feed poll/ingest cycle."""

    feed_url: str
    episodes_found: int = 0
    episodes_new: int = 0
    episodes_submitted: int = 0
    episodes_skipped: int = 0
    errors: List[str] = field(default_factory=list)
    processing_time: float = 0.0


class RSSFeedIngester:
    """
    Monitor and auto-ingest Arabic podcast episodes from RSS feeds.

    Parameters
    ----------
    state_dir : str | Path
        Directory for persisting seen-episode state (JSON).
    max_concurrent_downloads : int
        Maximum parallel downloads.
    """

    def __init__(
        self,
        state_dir: str | Path | None = None,
        max_concurrent_downloads: int = 2,
    ):
        self._state_dir = Path(state_dir) if state_dir else Path("outputs/feed_state")
        self._max_concurrent = max_concurrent_downloads
        self._seen_guids: Dict[str, datetime] = {}  # guid → first-seen time
        self._feeds: List[FeedConfig] = []
        self._on_new_episode: Optional[Callable] = None

    def add_feed(self, config: FeedConfig) -> None:
        """Add an RSS feed to monitor."""
        self._feeds.append(config)
        logger.info("Added feed: %s (%s)", config.name or config.url, config.url)

    def remove_feed(self, url: str) -> None:
        """Remove a feed by URL."""
        self._feeds = [f for f in self._feeds if f.url != url]

    @property
    def feeds(self) -> List[FeedConfig]:
        return list(self._feeds)

    def on_new_episode(self, callback: Callable[[FeedEpisode], None]) -> None:
        """Register a callback invoked for each newly discovered episode."""
        self._on_new_episode = callback

    def poll_feed(self, config: FeedConfig) -> FeedIngestResult:
        """
        Poll a single RSS feed and process new episodes.

        Parameters
        ----------
        config : FeedConfig
            Feed configuration.

        Returns
        -------
        FeedIngestResult
        """
        t0 = time.time()
        result = FeedIngestResult(feed_url=config.url)

        if not config.enabled:
            return result

        # Parse the feed
        try:
            episodes = self._parse_feed(config)
        except Exception as exc:
            result.errors.append(f"Feed parse error: {exc}")
            result.processing_time = time.time() - t0
            return result

        result.episodes_found = len(episodes)

        # Filter new episodes
        new_episodes = []
        for ep in episodes:
            guid = ep.episode_guid or self._make_guid(ep.audio_url)
            if guid not in self._seen_guids:
                new_episodes.append(ep)
                self._seen_guids[guid] = datetime.utcnow()
            else:
                result.episodes_skipped += 1

        result.episodes_new = len(new_episodes)

        # Submit new episodes (up to max per poll)
        to_submit = new_episodes[: config.max_episodes_per_poll]
        for ep in to_submit:
            try:
                if self._on_new_episode:
                    self._on_new_episode(ep)
                result.episodes_submitted += 1
                logger.info("Submitted new episode: %s", ep.title)
            except Exception as exc:
                result.errors.append(f"Submit error for '{ep.title}': {exc}")

        result.processing_time = time.time() - t0
        logger.info(
            "Feed poll [%s]: %d found, %d new, %d submitted",
            config.name or config.url,
            result.episodes_found,
            result.episodes_new,
            result.episodes_submitted,
        )
        return result

    def poll_all(self) -> List[FeedIngestResult]:
        """Poll all registered feeds."""
        return [self.poll_feed(f) for f in self._feeds]

    def load_state(self) -> None:
        """Load seen-episode state from disk."""
        state_file = self._state_dir / "seen_guids.json"
        if not state_file.exists():
            return
        try:
            import json
            with open(state_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            for guid, ts in data.items():
                try:
                    self._seen_guids[guid] = datetime.fromisoformat(ts)
                except (ValueError, TypeError):
                    self._seen_guids[guid] = datetime.utcnow()
            logger.info("Loaded %d seen episode GUIDs", len(self._seen_guids))
        except Exception as exc:
            logger.warning("Failed to load feed state: %s", exc)

    def save_state(self) -> None:
        """Persist seen-episode state to disk."""
        self._state_dir.mkdir(parents=True, exist_ok=True)
        state_file = self._state_dir / "seen_guids.json"
        try:
            import json
            data = {
                guid: ts.isoformat()
                for guid, ts in self._seen_guids.items()
            }
            with open(state_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.info("Saved %d seen episode GUIDs", len(data))
        except Exception as exc:
            logger.warning("Failed to save feed state: %s", exc)

    # ── Internal helpers ──────────────────────────────────────────────────

    def _parse_feed(self, config: FeedConfig) -> List[FeedEpisode]:
        """
        Parse an RSS/Atom feed and extract episode metadata.

        Uses feedparser if available, falls back to stdlib xml.etree.
        """
        try:
            import feedparser
            return self._parse_with_feedparser(config)
        except ImportError:
            logger.debug("feedparser not installed; using stdlib XML parser")
            return self._parse_with_stdlib(config)

    def _parse_with_feedparser(self, config: FeedConfig) -> List[FeedEpisode]:
        import feedparser  # type: ignore
        d = feedparser.parse(config.url)

        episodes = []
        for entry in d.entries:
            # Find audio enclosure
            audio_url = ""
            for link in getattr(entry, "enclosures", []):
                href = getattr(link, "href", "")
                mime = getattr(link, "type", "")
                if "audio" in mime or href.endswith((".mp3", ".m4a", ".wav", ".ogg")):
                    audio_url = href
                    break

            if not audio_url:
                # Try entry.link as fallback
                audio_url = getattr(entry, "link", "")

            if not audio_url:
                continue

            # Duration parsing
            duration = 0.0
            itunes_duration = getattr(entry, "itunes_duration", "")
            if itunes_duration:
                try:
                    parts = itunes_duration.split(":")
                    if len(parts) == 3:
                        duration = float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
                    elif len(parts) == 2:
                        duration = float(parts[0]) * 60 + float(parts[1])
                    else:
                        duration = float(itunes_duration)
                except (ValueError, IndexError):
                    pass

            # Filter by duration
            if duration > 0 and duration < config.min_duration_seconds:
                continue

            guid = getattr(entry, "id", "") or self._make_guid(audio_url)

            episodes.append(FeedEpisode(
                title=getattr(entry, "title", "Untitled"),
                audio_url=audio_url,
                publish_date=getattr(entry, "published", ""),
                description=getattr(entry, "summary", ""),
                duration_seconds=duration,
                episode_guid=guid,
                feed_url=config.url,
                language=config.language_filter,
            ))

        return episodes

    def _parse_with_stdlib(self, config: FeedConfig) -> List[FeedEpisode]:
        """Fallback RSS parser using xml.etree.ElementTree."""
        import xml.etree.ElementTree as ET
        from urllib.request import urlopen

        episodes = []
        try:
            with urlopen(config.url, timeout=30) as resp:
                tree = ET.parse(resp)
            root = tree.getroot()

            # Handle Atom vs RSS namespaces
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            items = root.findall(".//item") or root.findall(".//atom:entry", ns)

            for item in items[:50]:
                title_el = item.find("title")
                title = title_el.text if title_el is not None else "Untitled"

                # Find audio URL
                audio_url = ""
                enc = item.find("enclosure")
                if enc is not None:
                    audio_url = enc.get("url", "")

                link_el = item.find("link")
                if not audio_url and link_el is not None:
                    audio_url = link_el.text or link_el.get("href", "")

                if not audio_url:
                    continue

                guid_el = item.find("guid")
                guid = guid_el.text if guid_el is not None else self._make_guid(audio_url)

                episodes.append(FeedEpisode(
                    title=title,
                    audio_url=audio_url,
                    episode_guid=guid,
                    feed_url=config.url,
                    language=config.language_filter,
                ))
        except Exception as exc:
            logger.warning("Stdlib RSS parse failed for %s: %s", config.url, exc)

        return episodes

    @staticmethod
    def _make_guid(url: str) -> str:
        """Generate a stable GUID from a URL."""
        return hashlib.sha256(url.encode()).hexdigest()[:16]

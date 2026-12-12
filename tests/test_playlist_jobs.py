import os
import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, mock_open, patch

import main
import old_tracks_remove
import spotify
import youtube


def spotify_track(track_id, name="Song", added_at=""):
    return spotify.Track.save(
        {
            "id": track_id,
            "uri": f"spotify:track:{track_id}",
            "name": name,
            "artists": [{"id": "artist", "name": "Artist"}],
        },
        added_at=added_at,
    )


def search_result(video_id, published_at):
    return {"id": {"videoId": video_id}, "snippet": {"publishedAt": published_at}}


class YouTubeTests(unittest.TestCase):
    def test_previous_day_uses_sao_paulo_midnight(self):
        now = datetime(2026, 12, 11, 2, tzinfo=timezone.utc)
        start, end = main.previous_day(now)
        self.assertEqual(start.astimezone(timezone.utc), datetime(2026, 12, 9, 3, tzinfo=timezone.utc))
        self.assertEqual(end.astimezone(timezone.utc), datetime(2026, 12, 10, 3, tzinfo=timezone.utc))

    @patch("youtube._get")
    def test_missing_channel_items_warns_and_skips_lookup(self, get):
        start, end = main.previous_day(datetime(2026, 12, 11, 4, tzinfo=timezone.utc))
        for response in ({"pageInfo": {"totalResults": 0}}, {"items": []}):
            with self.subTest(response=response):
                get.reset_mock()
                get.return_value = response
                with self.assertLogs(level="WARNING") as logs:
                    self.assertEqual(youtube.process("@channel", start, end, "key"), [])
                self.assertIn("@channel", logs.output[0])
                get.assert_called_once_with("channels", "key", part="id", forHandle="@channel")

    @patch("youtube._get")
    def test_empty_video_search(self, get):
        start, end = main.previous_day(datetime(2026, 12, 11, 4, tzinfo=timezone.utc))
        get.side_effect = [{"items": [{"id": "channel"}]}, {"pageInfo": {"totalResults": 0}}]
        self.assertEqual(youtube.process("@channel", start, end, "key"), [])

    @patch("youtube._get")
    def test_unavailable_link_keeps_the_source_video(self, get):
        start, end = main.previous_day(datetime(2026, 12, 11, 4, tzinfo=timezone.utc))
        description = "https://www.youtube.com/watch?v=unavailable"
        get.side_effect = [
            {"items": [{"id": "channel"}]},
            {"items": [search_result("source", "2026-12-10T12:00:00Z")]},
            {"items": [{"id": "source", "snippet": {"title": "Song", "description": description}}]},
            {"pageInfo": {"totalResults": 0}},
        ]
        self.assertEqual(
            youtube.process("@channel", start, end, "key"),
            [youtube.Video("source", "Song", description)],
        )

    @patch("youtube.requests.get")
    def test_http_error_still_fails_the_lookup(self, get):
        start, end = main.previous_day(datetime(2026, 12, 11, 4, tzinfo=timezone.utc))
        response = youtube.requests.Response()
        response.status_code = 403
        get.return_value = response
        with self.assertRaisesRegex(RuntimeError, r"channels, 403"):
            youtube.process("@channel", start, end, "key")

    @patch("youtube._get")
    def test_search_filters_boundaries_and_reads_all_pages(self, get):
        start, end = main.previous_day(datetime(2026, 12, 11, 4, tzinfo=timezone.utc))
        get.side_effect = [
            {"items": [{"id": "channel"}]},
            {
                "items": [
                    search_result("today", "2026-12-11T03:00:00Z"),
                    search_result("midnight", "2026-12-10T03:00:00Z"),
                    search_result("earlier", "2026-12-10T02:59:59Z"),
                ],
                "nextPageToken": "next",
            },
            {"items": [search_result("second-page", "2026-12-10T18:00:00Z")]},
            {
                "items": [
                    {"id": "second-page", "snippet": {"title": "B", "description": ""}},
                    {"id": "midnight", "snippet": {"title": "A", "description": ""}},
                ]
            },
        ]
        self.assertEqual(
            [video.id for video in youtube.process("@channel", start, end, "key")],
            ["midnight", "second-page"],
        )
        self.assertEqual(get.call_args_list[2].kwargs["pageToken"], "next")
        self.assertEqual(get.call_args_list[3].kwargs["id"], "midnight,second-page")


class ScrapeTests(unittest.TestCase):
    def test_filters_existing_versions_and_duplicates_within_a_batch(self):
        existing = [spotify_track("existing", "A Song")]
        song = spotify_track("new")
        candidates = [
            spotify_track("existing", "Changed title"),
            spotify_track("different-edition", "  A   SONG  "),
            song,
            song,
            spotify_track("second-edition", " SONG "),
            spotify_track("other", "Another song"),
        ]
        self.assertEqual(main.new_track_uris(existing, candidates), [song.uri, "spotify:track:other"])

    def test_model_falls_back_to_description_for_missing_track_name(self):
        model = Mock()
        model.ask.side_effect = [{"artist": "Artist", "track": "Unknown"}, {"artist": "Artist", "album": "Album"}]
        video = youtube.Video("video", "Title", "Description")
        self.assertEqual(main.music_details(model, video), ("album", "Artist", "Album"))

    @patch("main.spotify")
    @patch("main.Model")
    @patch("main.youtube.process")
    @patch("builtins.open", mock_open(read_data="channel-a\nchannel-b\n"))
    def test_scrape_adds_shared_album_and_single_track_only_once(self, process, model, api):
        process.return_value = [
            youtube.Video("single", "Single", ""),
            youtube.Video("album", "Album", ""),
        ]
        model.return_value.ask.side_effect = [
            {"artist": "Artist", "track": "Song"},
            {"artist": "Artist", "album": "Album"},
        ]
        track = spotify_track("new")
        api.get_track.return_value = track
        api.get_album.return_value.id = "album"
        api.get_album_tracks.return_value = [track]
        api.get_playlist.return_value.id = "playlist"
        api.get_playlist_tracks.return_value = []
        api.get_token.return_value = "token"
        api.add_tracks.return_value = {"failed": 0}

        main.app("New Rock Hits", "model", 0.7)

        self.assertEqual(model.return_value.ask.call_count, 2)
        api.add_tracks.assert_called_once_with("playlist", [track.uri], "token")


class CleanupTests(unittest.TestCase):
    def test_retention_defaults_and_configured_values(self):
        for value, expected in [(None, 30), ("", 30), (" NULL ", 30), ("45", 45)]:
            with self.subTest(value=value), patch.dict(os.environ, clear=True):
                if value is not None:
                    os.environ["PLAYLIST_RETENTION_DAYS"] = value
                self.assertEqual(old_tracks_remove.retention_days(), expected)

        for value in ("0", "-1", "invalid"):
            with self.subTest(value=value), patch.dict(os.environ, PLAYLIST_RETENTION_DAYS=value):
                with self.assertRaisesRegex(ValueError, "PLAYLIST_RETENTION_DAYS"):
                    old_tracks_remove.retention_days()

    def test_cleanup_protects_recent_and_unknown_occurrences(self):
        cutoff = datetime(2026, 12, 1, tzinfo=timezone.utc)
        old = "2026-11-30T23:59:59Z"
        boundary = "2026-12-01T00:00:00Z"
        tracks = [
            spotify_track("expired", added_at=old),
            spotify_track("expired", added_at=old),
            spotify_track("recent", added_at=boundary),
            spotify_track("mixed", added_at=old),
            spotify_track("mixed", added_at=boundary),
            spotify_track("unknown", added_at=old),
            spotify_track("unknown", added_at="invalid"),
        ]
        self.assertEqual(old_tracks_remove.expired_uris(tracks, cutoff), ["spotify:track:expired"])


class SpotifyTests(unittest.TestCase):
    @patch("spotify.requests.get")
    def test_playlist_read_does_not_return_partial_data_when_a_page_fails(self, get):
        first_page = get.return_value
        first_page.json.return_value = {"items": [], "next": "https://api.spotify.com/next"}
        second_page = Mock()
        second_page.raise_for_status.side_effect = spotify.requests.HTTPError("rate limit")
        get.side_effect = [first_page, second_page]

        with self.assertRaises(spotify.requests.HTTPError):
            spotify.get_playlist_tracks("playlist", "token")

    @patch("spotify.requests.delete")
    def test_removal_splits_requests_at_the_api_limit(self, delete):
        tracks = [{"uri": f"spotify:track:{i}"} for i in range(101)]
        spotify.remove_tracks("playlist", tracks, "token")
        batches = [call.kwargs["json"]["items"] for call in delete.call_args_list]
        self.assertEqual(batches, [tracks[:100], tracks[100:]])


if __name__ == "__main__":
    unittest.main()

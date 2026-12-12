import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

import requests


YOUTUBE_API = "https://www.googleapis.com/youtube/v3"


@dataclass
class Video:
    id: str
    title: str
    description: str


def _get(endpoint: str, api_key: str, **params) -> dict:
    try:
        response = requests.get(
            f"{YOUTUBE_API}/{endpoint}", params={**params, "key": api_key}, timeout=30
        )
        response.raise_for_status()
    except requests.RequestException as error:
        status = error.response.status_code if error.response is not None else "sem resposta"
        raise RuntimeError(f"Erro na API do YouTube ({endpoint}, {status}).") from None
    return response.json()


def _get_videos(video_ids: list[str], api_key: str) -> dict[str, Video]:
    videos = {}
    for offset in range(0, len(video_ids), 50):
        data = _get("videos", api_key, part="snippet", id=",".join(video_ids[offset:offset + 50]))
        for item in data.get("items", []):
            snippet = item["snippet"]
            videos[item["id"]] = Video(item["id"], snippet["title"], snippet["description"])
    return videos


def process(channel_name: str, start: datetime, end: datetime, api_key: str) -> list[Video]:
    """Busca vídeos publicados em [start, end) e resolve links nas descrições."""
    channels = _get("channels", api_key, part="id", forHandle=channel_name).get("items", [])
    if not channels:
        logging.warning("Canal do YouTube não encontrado: %s", channel_name)
        return []

    params = {
        "part": "snippet",
        "channelId": channels[0]["id"],
        "type": "video",
        "order": "date",
        "publishedAfter": (start - timedelta(seconds=1)).isoformat(timespec="seconds"),
        "publishedBefore": end.isoformat(timespec="seconds"),
        "maxResults": 50,
    }
    video_ids = {}
    while True:
        page = _get("search", api_key, **params)
        for item in page.get("items", []):
            published = datetime.fromisoformat(item["snippet"]["publishedAt"].replace("Z", "+00:00"))
            if start <= published < end:
                video_ids[item["id"]["videoId"]] = None

        page_token = page.get("nextPageToken")
        if not page_token:
            break
        params["pageToken"] = page_token

    videos = _get_videos(list(video_ids), api_key)
    links_by_video = {}
    linked_ids = {}
    for video_id, video in videos.items():
        links_by_video[video_id] = re.findall(
            r"https://www\.youtube\.com/watch\?v=([\w-]+)", video.description
        )
        linked_ids.update(dict.fromkeys(links_by_video[video_id]))

    linked_videos = videos | _get_videos(
        [video_id for video_id in linked_ids if video_id not in videos], api_key
    )
    tracks = {}
    for video_id in video_ids:
        if video_id not in videos:
            continue
        references = [
            linked_videos[link_id] for link_id in links_by_video[video_id]
            if link_id in linked_videos
        ]
        for video in references or [videos[video_id]]:
            tracks[video.id] = video
    return list(tracks.values())

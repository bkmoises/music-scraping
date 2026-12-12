import argparse
import logging
import os
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

import spotify
import youtube
from model import Model


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logging.getLogger("langchain").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

SCRAPE_TIMEZONE = ZoneInfo("America/Sao_Paulo")
DEFAULT_PLAYLIST = "New Rock Hits"
DEFAULT_MODEL = "openai/gpt-oss-20b"

parser = argparse.ArgumentParser(description="Busca músicas dos vídeos publicados ontem no YouTube.")
parser.add_argument("--model_name", default=DEFAULT_MODEL, help="Modelo de extração da Groq.")
parser.add_argument("--temperature", type=float, default=0.7, help="Temperatura do modelo.")
parser.add_argument("--playlist_name", default=DEFAULT_PLAYLIST, help="Nome da playlist no Spotify.")


def previous_day(now: datetime) -> tuple[datetime, datetime]:
    today = now.astimezone(SCRAPE_TIMEZONE).date()
    start = datetime.combine(today - timedelta(days=1), time.min, SCRAPE_TIMEZONE)
    end = datetime.combine(today, time.min, SCRAPE_TIMEZONE)
    return start, end


def normalize_name(name: str) -> str:
    return " ".join(name.casefold().split())


def music_details(model: Model, video: youtube.Video) -> tuple[str, str, str] | None:
    for text in (video.title, video.description):
        if not text.strip():
            continue
        details = model.ask(text)
        if not isinstance(details, dict):
            continue
        artist = details.get("artist")
        if not isinstance(artist, str) or normalize_name(artist) in ("", "unknown"):
            continue
        for kind in ("track", "album"):
            name = details.get(kind)
            if isinstance(name, str) and normalize_name(name) not in ("", "unknown"):
                return kind, artist.strip(), name.strip()
    return None


def new_track_uris(existing: list[spotify.Track], candidates: list[spotify.Track]) -> list[str]:
    seen_uris = {track.uri for track in existing}
    seen_names = {
        (track.artist.id or normalize_name(track.artist.name), normalize_name(track.name))
        for track in existing if track.artist.name and track.name
    }
    uris = []
    for track in candidates:
        if not track.uri or track.uri in seen_uris:
            continue
        name = None
        if track.artist.name and track.name:
            name = (track.artist.id or normalize_name(track.artist.name), normalize_name(track.name))
            if name in seen_names:
                continue
        if name:
            seen_names.add(name)
        seen_uris.add(track.uri)
        uris.append(track.uri)
    return uris


def app(playlist_name: str, model_name: str, temperature: float):
    start, end = previous_day(datetime.now(SCRAPE_TIMEZONE))
    logging.info("Buscando publicações de %s (%s).", start.date(), SCRAPE_TIMEZONE)

    with open("channels.txt", encoding="utf-8") as channels:
        channel_list = dict.fromkeys(line.strip() for line in channels if line.strip())

    videos = {}
    for channel_name in channel_list:
        for video in youtube.process(channel_name, start, end, os.environ.get("YT_API_KEY")):
            videos[video.id] = video

    if not videos:
        logging.info("Nenhum vídeo encontrado para %s.", start.date())
        return

    model = Model(model_name=model_name, temperature=temperature)
    matches = {}
    for video in videos.values():
        details = music_details(model, video)
        if details:
            kind, artist, name = details
            matches.setdefault((kind, normalize_name(artist), normalize_name(name)), details)

    if not matches:
        logging.info("Nenhuma música identificada para %s.", start.date())
        return

    token = spotify.get_token(
        os.environ.get("REFRESH_TOKEN"), os.environ.get("CLIENT_ID"), os.environ.get("CLIENT_SECRET")
    )
    playlist = spotify.get_playlist(os.environ.get("USER_ID"), playlist_name, token, exact=True)
    if playlist is None:
        raise RuntimeError(f"Playlist do Spotify não encontrada: {playlist_name}")

    candidates = []
    album_ids = set()
    for kind, artist, name in matches.values():
        if kind == "album":
            album = spotify.get_album(artist, name, token)
            if album and album.id not in album_ids:
                album_ids.add(album.id)
                candidates.extend(spotify.get_album_tracks(album.id, token))
        else:
            track = spotify.get_track(artist, name, token)
            if track:
                candidates.append(track)

    if not candidates:
        return

    existing_tracks = spotify.get_playlist_tracks(playlist.id, token)
    uris = new_track_uris(existing_tracks, candidates)
    if not uris:
        logging.info("Todas as faixas encontradas já estão na playlist.")
        return

    stats = spotify.add_tracks(playlist.id, uris, token)
    if stats["failed"]:
        raise RuntimeError(f"Falha ao adicionar {stats['failed']} faixa(s) ao Spotify.")


if __name__ == "__main__":
    load_dotenv()
    args = parser.parse_args()
    app(args.playlist_name, args.model_name, args.temperature)

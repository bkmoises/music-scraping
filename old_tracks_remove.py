import logging
import os
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv

import spotify


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")

RETENTION_ENV = "PLAYLIST_RETENTION_DAYS"


def retention_days() -> int:
    value = os.environ.get(RETENTION_ENV, "").strip()
    if value.casefold() in ("", "null"):
        return 30

    try:
        days = int(value)
        if days < 1:
            raise ValueError
        # Validate that this value can be used to calculate a cutoff.
        datetime.now(timezone.utc) - timedelta(days=days)
    except (ValueError, OverflowError):
        raise ValueError(f"{RETENTION_ENV} deve ser um número inteiro positivo de dias válido.") from None

    return days


def expired_uris(tracks: list[spotify.Track], cutoff: datetime) -> list[str]:
    expired = {}
    protected = set()
    for track in tracks:
        if not track.uri:
            continue

        try:
            added_at = datetime.fromisoformat((track.added_at or "").replace("Z", "+00:00"))
        except ValueError:
            protected.add(track.uri)
            continue

        if added_at.tzinfo is None or added_at >= cutoff:
            protected.add(track.uri)
        else:
            expired[track.uri] = None

    # O Spotify remove pelo URI, que pode ter ocorrências com datas diferentes.
    return [uri for uri in expired if uri not in protected]


def main(user_id: str, refresh_token: str, client_id: str, client_secret: str):
    days = retention_days()
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    token = spotify.get_token(refresh_token, client_id, client_secret)
    playlist = spotify.get_playlist(user_id, "New Rock Hits", token, exact=True)
    if playlist is None:
        raise RuntimeError("Playlist do Spotify não encontrada: New Rock Hits")

    tracks = spotify.get_playlist_tracks(playlist.id, token)
    uris = expired_uris(tracks, cutoff)
    if not uris:
        logging.info("Nenhuma faixa elegível para remoção com retenção de %d dias.", days)
        return

    logging.info("Removendo %d URI(s) adicionados há mais de %d dias.", len(uris), days)
    spotify.remove_tracks(playlist.id, [{"uri": uri} for uri in uris], token)


if __name__ == "__main__":
    load_dotenv()
    main(
        user_id=os.environ.get("USER_ID"),
        refresh_token=os.environ.get("REFRESH_TOKEN"),
        client_id=os.environ.get("CLIENT_ID"),
        client_secret=os.environ.get("CLIENT_SECRET"),
    )

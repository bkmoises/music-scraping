# YouTube Music Scraping

Projeto para extração estruturada de dados musicais (faixas e álbuns) de canais do YouTube, com integração automática à playlist do Spotify do usuário, usando inteligência artificial para automação da classificação das músicas.

## O que o projeto faz?

- Scrapeia informações de vídeos de um canal do YouTube
- Usa IA (Large Language Model) via [LangChain](https://python.langchain.com/) para identificar se o vídeo menciona música, álbum ou outro
- Extrai metadados (artista, faixa, álbum)
- Busca e adiciona faixas e álbuns na playlist "New Rock Hits" do usuário no Spotify, evitando duplicatas

## Funcionalidades principais

- Coleta as publicações do dia anterior, da meia-noite até a meia-noite seguinte no fuso `America/Sao_Paulo`.
- Processamento automático de descrições/textos dos vídeos usando IA
- Busca dados na API do Spotify
- Faz interface segura usando variáveis de ambiente para credenciais sensíveis
- Tolerante a falhas com tentativas automáticas

## Como usar

### Pré-requisitos

- Python 3.10+
- Uma API Key do YouTube
- Credenciais OAuth e tokens do Spotify
- Chave da Groq no [plano gratuito](https://console.groq.com/docs/rate-limits) para usar `openai/gpt-oss-20b` dentro da cota desse plano.
- Variáveis de ambiente bem configuradas (`CLIENT_ID`, `USER_ID`, `CLIENT_SECRET`, `REFRESH_TOKEN`, `YT_API_KEY`, ...)

### Instalação

```bash
git clone https://github.com/bkmoises/music-scraping.git
cd music-scraping
pip install -r requirements.txt
```

### Configuração

Crie um arquivo `.env` na raiz do projeto:

```
CLIENT_ID=seu_client_id_spotify
USER_ID=seu_user_id_spotify
CLIENT_SECRET=sua_client_secret_spotify
REFRESH_TOKEN=seu_refresh_token_spotify
YT_API_KEY=sua_api_key_do_youtube
GROQ_API_KEY=sua_api_key_do_groq
```

### Coleta diária

Mantenha um identificador de canal por linha em [channels.txt](channels.txt), como `centurymedia`. O prefixo `@` é opcional.

```bash
python main.py
```

O script usa o título e, quando necessário, a descrição para extrair artista, faixa ou álbum. Ele também pode usar os vídeos referenciados nas descrições das publicações do dia anterior. O destino padrão é a playlist existente `New Rock Hits` da conta configurada em `USER_ID`. Use `--playlist_name "Outra playlist"` para escolher outra playlist existente ou `python main.py --help` para ver as opções do modelo.

A deduplicação compara as URIs e o artista e título normalizado, tanto com as faixas já na playlist quanto com as candidatas da execução. Versões do mesmo artista com o mesmo título são tratadas como a mesma faixa.

### Limpeza da playlist

```bash
PLAYLIST_RETENTION_DAYS=45 python old_tracks_remove.py
```

`PLAYLIST_RETENTION_DAYS` aceita um inteiro positivo. Quando ausente, vazia ou igual a `null`, a retenção é de 30 dias. O script lê a variável do ambiente ou do `.env` e remove faixas adicionadas há mais tempo que o limite em `New Rock Hits`. Se a mesma URI tiver uma ocorrência recente ou com data desconhecida, todas as ocorrências dessa URI são preservadas.

No GitHub Actions, defina `PLAYLIST_RETENTION_DAYS` em **Settings → Secrets and variables → Actions → Variables** para mudar a retenção das execuções agendadas. Para playlists privadas, inclua o escopo `playlist-read-private` na autorização do Spotify.

### Testes

```bash
python -m unittest discover -s tests
```

## Observações

- O projeto não baixa música, apenas mapeia e registra faixas/albuns citados nos vídeos para uma playlist do Spotify.
- Ideal utilizar para canais de divulgação musical.
- Dependente das APIs externas (YouTube, Spotify, Groq/IA).

## Requisitos das variáveis de ambiente

- `CLIENT_ID`/`CLIENT_SECRET`/`REFRESH_TOKEN`: Chaves e token de autenticação do Spotify
- `USER_ID`: ID do usuário no Spotify
- `YT_API_KEY`: API Key do YouTube (Cloud Console)
- `GROQ_API_KEY` é a chave usada na extração.

## Dependências principais

- [LangChain](https://langchain.com/)
- [Requests](https://docs.python-requests.org/)
- [python-dotenv](https://pypi.org/project/python-dotenv/)
- [Tqdm](https://github.com/tqdm/tqdm)
- [Pydantic](https://docs.pydantic.dev/)
- [Tenacity (retry)](https://tenacity.readthedocs.io/)

## Licença

[MIT](LICENSE)

---

**Autor:** [bkmoises](https://github.com/bkmoises)



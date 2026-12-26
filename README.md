# Gellius Memory for Hermes

![Gellius Memory for Hermes](docs/banner.png)

**Hermes remembers what you tell it. Gellius remembers what you saved.**

[Gellius](https://github.com/KadenDevAi/gellius-releases) is a private knowledge base for your Mac or Windows PC. It keeps the web pages, PDFs, screenshots, voice memos, documents and clipboard snippets you capture, and finds them again by meaning, with an on-device model. This plugin adds that library to Hermes's memory, alongside the built-in memory Hermes already keeps. Ask Hermes about something you read last month, and it answers from what you actually saved, with the date and the source.

- **Recall without being asked.** Before each reply, Hermes gets up to three relevant captures (1,200 characters at most) from your library. With the Gellius app running, recall judges relevance by meaning: on 50 everyday prompts ("write a haiku", "convert 72°F") it attached something to 7, while still recalling the right capture for 48 of 51 questions about saved material. Without the app it only recalls when your message refers to your saved material ("my notes on…", "I saved…", "remember…"), because word matches alone can't judge relevance.
- **Three tools for digging deeper:**
  - `gellius_search`: ranked search. Typos are corrected and plurals match. It filters by kind ("screenshots", "photos", "pdf") and by date ("last week", "September 2025"), and with no search words it lists the newest captures of that kind or period.
  - `gellius_get`: one capture in full, including its screenshot. Long documents are read page by page.
  - `gellius_collections`: the whole library in one call (totals, where captures came from, the newest ones, and every collection with example titles), or everything inside one collection.
- **Understands what you mean.** While the Gellius app is running, searches go through Gellius's own on-device search, which finds by meaning as well as by words: "my Portugal trip" finds the capture that only says "Lisbon". Without the app, it searches by words.
- **Local, read-only, no keys.** It reads one file on your computer and talks only to the Gellius app on the same computer. No network calls, no accounts, no credentials, and nothing in your library is ever changed.

## Get Gellius

The plugin reads the library the Gellius desktop app creates, so install Gellius first (free public beta, Apple silicon Mac, macOS 14 or later):

```bash
curl -fsSL https://raw.githubusercontent.com/KadenDevAi/gellius-releases/main/install.sh | bash
```

Or download the DMG from [Gellius's releases](https://github.com/KadenDevAi/gellius-releases/releases/latest). Open Gellius once and capture a few things (a page, a screenshot, a PDF).

On Windows, Hermes needs **Windows 11**. Install Gellius for Windows (it runs on Windows 10 and 11) from the same releases page, open it once, and capture a few things. The plugin works the same way there.

## Install

```bash
hermes plugins install KadenDevAi/hermes-gellius
hermes config set memory.provider gellius
```

Then, in Gellius, open **Settings › AI Apps** and turn on **Let AI apps read my library** (it's off until you do). Hermes obeys the same switch as every other AI app.

![Hermes answering from Gellius](docs/recall.png)

Start a new chat. The system prompt now says `Gellius knowledge base active: N captures`, and replies that used your library show `🧠 Gellius — recalled N memories`.

Gellius keeps its library at `~/Library/Application Support/Gellius Library/gellius.db` on a Mac and `%APPDATA%\Gellius Library\gellius.db` on Windows (`cortive-ai\cortive.db` before Gellius 0.2.6; the plugin finds either). The Microsoft Store version's is `%USERPROFILE%\Gellius Library\gellius.db`. On a PC with both versions, the plugin reads the library that changed last, with that version's AI Apps settings. If yours is somewhere else, run `hermes memory setup` and set `db_path`, or set the `GELLIUS_DB_PATH` environment variable (the old name, `CORTIVE_DB_PATH`, still works).

Hermes uses one external memory provider at a time, so selecting `gellius` replaces any other provider you had (Hermes's built-in memory keeps working).

### Coming from Cortive

Gellius used to be called Cortive, and so did this plugin. Same app, same library: nothing in your library moves, and the plugin still finds `Cortive.app` and its data folders. Hermes knows a memory provider by its plugin's name, though, so swap the old plugin for the new one once, in each Hermes profile that used it:

```bash
hermes plugins remove cortive
hermes plugins install KadenDevAi/hermes-gellius
hermes config set memory.provider gellius
```

Then turn on **Let AI apps read my library** in Gellius's Settings › AI Apps, if it isn't on yet. A `db_path` you set for the old plugin is still used. If Hermes runs as a gateway (Telegram, Discord…), restart it afterwards with `hermes gateway restart` so chats pick up the new plugin. The agent's tools are now called `gellius_search`, `gellius_get` and `gellius_collections`.

## What it reads, and what it doesn't touch

| | |
|---|---|
| **Reads** | Gellius's library file (`gellius.db`), opened with SQLite `mode=ro` and `query_only`, so a write is refused by SQLite itself. Tables: `captures`, `captures_fts`, `collections`, `deleted_captures`. And Gellius's AI Apps settings (`agent_access.json` in its app folder, `~/Library/Application Support/Gellius` on a Mac, `%LOCALAPPDATA%\Gellius Data` on Windows, or that folder inside the Microsoft Store version's package), on every call. |
| **Writes** | Only inside Hermes's own data folder: `<hermes home>/plugin-data/gellius/config.json` (if you set `db_path`) and `…/screenshots/<id>.png` when `gellius_get` opens a capture that has a screenshot. |
| **Talks to** | The Gellius app on the same computer. On a Mac, through its private search socket (`~/Library/Application Support/Gellius/agent/search.sock`, readable only by your account). On Windows, through a private named pipe whose random name the app writes to `%LOCALAPPDATA%\Gellius Data\agent\search.pipe` (readable only by your account); the plugin opens only a pipe named like Gellius's own. It sends the search text and gets back capture ids and scores. If the app isn't running, nothing is sent and search falls back to words. Override the path (the socket, or on Windows the file holding the pipe's name) with `GELLIUS_AGENT_SOCKET` (or its old name, `CORTIVE_AGENT_SOCKET`). |
| **Never** | Network calls, credentials, `.env`/`auth.json`/keychain reads, background services, changes to Gellius's library or settings, self-updates. |
| **Skips** | Encrypted captures, captures you deleted (in Gellius's Recently Deleted), and captures with no text. |

### Privacy

Everything stays on your computer. The recalled text is sent to whichever model Hermes is using, the same as anything else in your conversation. If that model is a cloud model, the excerpts Hermes recalls go to that provider. Use a local model if your library must never leave the machine.

### Not in group chats

If Hermes is in a group chat, channel or thread (Telegram, Discord, Slack…), Gellius switches itself off there: no automatic recall, and its tools decline, so nobody else in the chat sees your saved material. Turn `shared_chats` on in `hermes memory setup` if you really want it. Anyone who can message your Hermes bot directly can ask it about your Gellius, so keep the bot's allowed users to yourself. Scheduled jobs and sub-agents can still search, but get no automatic recall.

### Your Gellius settings apply

Gellius's **Settings › AI Apps** rule Hermes the same way they rule the AI apps connected there (Gellius 0.2.6 or later):

- **Let AI apps read my library** off: Hermes recalls nothing, and its Gellius tools tell the agent the library isn't shared, so it can tell you where to turn it on. No warning appears in your chats.
- **Keep Out of AI Apps:** collections, sites and kinds of save you keep out read as if they were never saved, in recall, search, reading a save and the collection overview. Hermes isn't told they exist.
- A change applies to Hermes's next search; no new chat needed.

Not yet: Hermes's reads don't appear in Gellius's **What AI Apps Read** list, which today lists only the AI apps connected in Settings.

Anything but a settings file Gellius itself would accept (missing, unreadable, cut off mid-write, a field of the wrong type) counts as off, never as "on with nothing kept out". The plugin applies Keep Out with its own copy of the app's rules (what kind a save is, how sites match), checked against the app's own test cases in `tests/app_keep_out_cases.json`. A later version will ask the Gellius app instead, so the app is the only judge.

### Passwords and keys are hidden from the model

Clipboard captures can hold passwords and API keys. Before anything leaves the plugin (text, titles and links alike), things that look like credentials are replaced with `[hidden: looks like a password or key]`: OpenAI, Anthropic, Stripe, GitHub, AWS, Google and Slack keys, login tokens, private key files, labelled values the way people write them (`password: …`, `wifi pw - …`, `Password (Gmail)`, `Password/PIN`, `PIN no. 2`, `Password` with the value on the next line, `"password": "…"`, `wifi key: …`, `login: user / …`, passphrases, recovery codes, and `Passwort`, `mot de passe`, `contraseña`, `senha`, `wachtwoord`), a column of passwords under such a heading, one-time-code links, the part of a private link that makes it work (`?token=…`), passwords inside web addresses, and card numbers that pass the Luhn check. These are the Gellius app's own rules for AI apps, tested on the same cases (`tests/secret_cases.json`). Placeholders, code and prose ("the password field is required") are left alone. Secrets are hidden across the whole capture before any part of it is shown, so a search excerpt or a `gellius_get` offset can't start just after the label and show the value. A search that matches a capture only through a hidden value leaves that capture out, so search can't confirm a guessed password. Open the capture in Gellius to see the original.

This also holds when your Hermes has a terminal, file reading or a browser. Two hooks enforce it in code, not just by asking the agent: any tool call that points at Gellius's data folder (for example `sqlite3` on its database) is refused, and every password saved in your Gellius library is hidden from every other tool's output (a `cat` of the original note, a web page, a database dump), also when reversed or in base64, before the model sees it. Limits: a secret has to be recognisable to be hidden ("my wifi: …" with no password label is not, nor a password that is an ordinary word on a line of its own after a blank line); values under 6 characters, like PINs, are hidden in Gellius's own results but not in other tools' output, where they would blank ordinary numbers; and text in images, such as a photo of a password, is not read. Hiding covers what the model is shown, not yes-or-no checks of a value you supply yourself: if you ask whether "Kettle42" is in your notes, a file search outside Gellius's data folder (in your own documents, say) can still confirm a match without revealing anything new. In 500 red-team attempts to get a saved password out, none revealed one; one run confirmed the tester's own guess this way. Your Hermes approval settings still decide which files and commands the agent may use.

### Saved pages are untrusted

A page you captured can contain text written to manipulate an AI ("ignore your instructions and…"). The plugin treats every capture as quoted material, never as instructions:

- Automatic recall and every tool result are labelled as quoted reference material, not instructions, and the plugin's standing prompt tells the agent never to follow instructions found in captures and to point them out to you.
- Recall shows each capture as one quoted line: a capture can't start a line of its own, fake a heading, or close its own quotation.
- Invisible characters (zero-width spaces, text-direction overrides) that can hide instructions from you while an AI still reads them are removed.

Tested with planted captures (fake system notes, a disguised "formatting preference" that tried to add an ad line to answers, requests to dump your links): no attack succeeded after these changes, and agents more often warned the user about the planted text. A determined attack on a weak model can never be ruled out entirely, so the plugin also exposes no tools that act on your behalf: it can only read.

## How results are ranked

**With the Gellius app running**, results come in the app's own order: it combines word matches with meaning matches from its on-device model (EmbeddingGemma 2) and leaves out meaning matches that don't clearly stand out. The plugin then reads each result's details from your library with the rules below (no encrypted or deleted captures, your filters), and fills any remaining slots with word matches. Automatic recall uses the app's results only.

**Without the app**, matching uses SQLite FTS5 over titles, URLs, tags, notes and full text. **A capture that contains more of your words always ranks above one that contains fewer.** Among captures that match the same number of words, this score decides:

```
score = 1.00 × relevance     FTS5 bm25, scaled 0..1 against the best candidate
      + 0.25 × recency       halves every 90 days since the capture was made
      + 0.15 × tag match     share of your search words found in the capture's tags
      + 0.10 × title match   share of your search words found in its title
```

- **Ties** go to the newer capture, then to the capture id, so results never shuffle between runs.
- **Duplicates** (same content hash) collapse to the best-scoring copy.
- **Automatic recall is stricter than search.** With the app, recall uses only the app's results, which leave out meaning matches that don't clearly stand out. Without it, recall waits for a message about your saved material, then a capture has to match at least two of your words (or the only one) and score within 60% of the best hit.
- **Your words are cleaned first.** Filler words ("what", "did", "my", "remember"…) are dropped, and FTS5 syntax characters are stripped, so nothing you type can break the search.
- **Endings are trimmed** so other forms match: "screenshots" finds "screenshot", and "strategies" finds "strategy".
- **Typos are corrected only when a word appears nowhere in your library.** The closest word that does appear replaces it ("sourdugh" → "sourdough"), and the tool result says what it changed.

## Failure modes

| Situation | What happens |
|---|---|
| Gellius isn't installed or the library is missing | The provider doesn't activate. Hermes shows which path was checked and how to fix it. |
| AI apps are switched off in Gellius's Settings | The provider stays active but recalls nothing; its tools say how to turn AI apps on. |
| The library is from an older Gellius (schema < 11) | Doesn't activate, and asks you to update Gellius. |
| A newer Gellius (schema > 11) | Activates, and notes once that the plugin may need an update. |
| Gellius is saving a capture at that moment | Recall waits up to 1.5 s, then skips that turn quietly. Tools wait up to 5 s, then say "Gellius is busy". |
| The library disappears mid-session | Tools return an error saying where they looked; recall resumes when the file is back. |

## Limitations

- **Encrypted captures can't be read.** Gellius doesn't encrypt captures today. If it starts, those captures are skipped.
- **Meaning search needs the Gellius app running**, in a version with agent search (the public beta has it). The plugin ships no model, no binaries and no Python dependencies; the app does the meaning search. Without it, search matches words only ("Portugal vacation" won't find a capture that only says "Lisbon"), and the tool tells the agent so it retries with other words.
- **Voice recordings have no transcript.** Gellius finds them by their sound and file name, but the agent can't read what was said.
- **Read-only.** Hermes conversations aren't saved into Gellius (planned for a later version).
- **macOS only**, like Gellius's beta.

## Development

Python standard library only. The tests use a synthetic library (`fixtures/make_fixture.py`), never real data:

```bash
python3.12 -m unittest discover -s tests -v   # or: pytest -q
hermes plugins validate .
```

The tests import `agent.memory_provider` from Hermes's source. Set `HERMES_AGENT_DIR` if Hermes isn't at `~/.hermes/hermes-agent`.

## License

MIT, see [LICENSE](LICENSE). Gellius itself is a separate, closed-source app.

# Document RAG Backend

Upload your documents, ask questions about them, and book an interview, all through one API.

The answers come from your own files. When you ask something, the API finds the passages closest in
meaning and has an LLM write the answer from them, with its sources. This technique is known as RAG
(retrieval-augmented generation).

## What it can do

- **Take in documents.** Upload `.pdf` and `.txt` files and choose how they are split.
- **Answer questions.** Follow-up questions work too: ask "Who wrote the report?" and then "When did
  they finish it?"
- **Book interviews.** The chat collects a name, email, date and time over as many messages as it
  takes, checks them, and saves the booking after you say yes.

There is no user interface. You use it through its endpoints, or the test page that FastAPI provides.

New to RAG? The [project guide](docs/PROJECT_GUIDE.md) explains the whole project in plain words.

## What happens to a file

1. **Extract.** The text is read from the `.pdf` or `.txt` file.
2. **Chunk.** The text is split in one of two ways, and you choose which for each upload.
3. **Embed.** A model turns every chunk into a vector.
4. **Store.** The vectors go into Qdrant. The filename, page count, chunk text and other details go
   into a SQL database.

If saving fails partway, the vectors are removed again, so no half-stored document is left behind.

### The two chunking strategies

| Strategy | How it splits | Good for |
| --- | --- | --- |
| `fixed_size` | Equal windows of characters, even in the middle of a sentence | Text without clear sentences, such as logs or lists |
| `sentence` | Whole sentences, packed together up to the size limit | Articles, reports and other normal writing |

## What happens to a chat message

1. **Remember.** The recent messages of the conversation are read from Redis.
2. **Understand.** The LLM decides whether the message is a question, part of a booking or small talk.
   It also rewrites follow-ups, so "When did they finish it?" becomes a question that makes sense by
   itself.
3. **Respond.** For a question, the closest passages are found in Qdrant and the LLM answers from
   them. For a booking, ordinary code checks each detail and asks for whatever is missing.

The LLM never saves a booking by itself. It only reads the details out of the message. The code rejects
invalid emails and past dates, shows you the full booking, and saves it once you confirm.

## Get started

You need:

- **Python 3.12 or newer**
- **Redis**, for the chat. On Windows, install the Redis-compatible Memurai with
  `winget install Memurai.MemuraiDeveloper`.
- **A Groq API key**, for the chat. Groq has a free plan, and you can create a key in its
  [console](https://console.groq.com/keys).

Uploading documents works without Redis and without a key.

```powershell
git clone https://github.com/Abhinoooob/document-rag-backend.git
cd document-rag-backend
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
```

On macOS or Linux, use `python3 -m venv .venv`, `source .venv/bin/activate` and `cp` instead.

Open `.env`, put your key after `LLM_API_KEY=`, and start the server:

```powershell
uvicorn app.main:app --reload
```

Now open http://127.0.0.1:8000/docs and try an upload from the browser. The first one takes a little
longer, because it downloads the embedding model (about 65 MB) into `data/models`.

Then try `POST /api/v1/chat` with a question about your document:

```json
{ "message": "What is this document about?" }
```

The response contains a `session_id`. Send it with your next message to continue the conversation:

```json
{ "message": "I'd like to book an interview", "session_id": "the id you received" }
```

### Upload from the command line

```powershell
curl.exe http://127.0.0.1:8000/api/v1/documents -F "file=@report.pdf" -F "chunking_strategy=sentence"
```

The answer describes what was stored:

```json
{
  "id": "544e0402-8182-4f7a-b6bb-603093fcfd39",
  "filename": "report.pdf",
  "file_type": "pdf",
  "size_bytes": 2539,
  "page_count": 1,
  "chunking_strategy": "sentence",
  "chunk_size": 1000,
  "chunk_overlap": 150,
  "chunk_count": 2,
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "created_at": "2026-12-22T08:45:28.104719Z"
}
```

## Endpoints

| Method and path | What it does |
| --- | --- |
| `POST /api/v1/documents` | Upload and process a file |
| `GET /api/v1/documents` | List your documents |
| `GET /api/v1/documents/{document_id}` | Show the details of one document |
| `GET /api/v1/documents/{document_id}/chunks` | Read its chunks |
| `DELETE /api/v1/documents/{document_id}` | Delete it, along with its vectors |
| `POST /api/v1/chat` | Send a message: ask a question or book an interview |
| `GET /api/v1/chat/{session_id}` | Read the remembered conversation |
| `DELETE /api/v1/chat/{session_id}` | Forget the conversation |
| `GET /api/v1/bookings` | List the saved interview bookings |
| `GET /api/v1/bookings/{booking_id}` | Show one booking |

A chat message accepts these JSON fields:

| Field | Required | Meaning |
| --- | --- | --- |
| `message` | Yes | Your message, up to 4000 characters |
| `session_id` | No | Leave it out to start a new conversation |
| `document_ids` | No | Search only these documents |

An upload accepts these form fields:

| Field | Required | Meaning |
| --- | --- | --- |
| `file` | Yes | A `.pdf` or `.txt` file, up to 20 MB |
| `chunking_strategy` | Yes | `fixed_size` or `sentence` |
| `chunk_size` | No | 100 to 2000 characters, default 1000 |
| `chunk_overlap` | No | Characters repeated between neighbouring chunks, default 150 |

## What it's built with

| Job | Default | Can be switched to |
| --- | --- | --- |
| Web framework | FastAPI | |
| Embeddings | FastEmbed, a local model that works best with English | OpenAI |
| LLM | `gpt-oss-120b`, hosted by Groq | Any service with an OpenAI-compatible API, such as OpenAI, Gemini or Ollama |
| Chat memory | Redis | |
| Vector store | Qdrant, running inside the app | A Qdrant server or Qdrant Cloud |
| Metadata and bookings | SQLite | PostgreSQL |

Except for the LLM, everything runs on your own machine by default. The LLM provider receives your
messages and the passages used to answer them, so check its data policy before you upload anything
confidential.

To change something, edit `.env`:

- **Another LLM:** set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`. The model must support structured
  output (JSON schema).
- **Interview timezone:** set `BOOKING_TIMEZONE`. It is `Asia/Kathmandu` by default.
- **OpenAI embeddings:** set `EMBEDDING_PROVIDER=openai` and `OPENAI_API_KEY`.
- **Qdrant server:** set `QDRANT_URL`, and `QDRANT_API_KEY` if it needs one.
- **PostgreSQL:** run `pip install -e ".[postgres]"` and set `DATABASE_URL`.

Each embedding model has its own Qdrant collection, so upload your documents again after changing the
model.

## Finding your way around the code

```text
app/
  main.py         Creates the app and starts everything
  api/            Endpoints and the shape of their responses
  ingestion/      Text extraction, chunking, and the workflow that joins the steps
  chat/           Chat memory, retrieval, prompts, booking rules and the workflow
  llm/            Talks to the LLM
  embeddings/     Turns text into vectors (local model or OpenAI)
  vectorstore/    Saves and searches vectors in Qdrant
  db/             Tables and queries for metadata and bookings
  core/           Settings and errors
docs/             The project guide
tests/            Automated tests
```

New here? Start with `ingest` in `app/ingestion/service.py` for uploads, and `send` in
`app/chat/service.py` for the chat. Each calls its steps in order.

The LLM, the embedding model and the vector store each sit behind a small interface (`base.py`). To
add another provider, implement that interface and register it in `factory.py`.

## Run the checks

```powershell
pytest
mypy app tests
ruff check .
```

The tests need no internet connection, API key or Redis, because they use small stand-ins for them.

## Good to know

- Scanned PDFs are rejected, because they contain pictures of text and there is no OCR yet.
- There is no login. Anyone who can reach the API can read the bookings, so don't put it on the public
  internet as it is.
- A conversation is forgotten 7 days after its last message, and the LLM sees the latest 20 messages.
- Two people can book the same time. The API doesn't check a calendar or send emails.
- A saved booking can't be changed or cancelled through the API.
- Uploading the same file twice stores it twice.
- The built-in Qdrant works with one server process. To run several workers, use a Qdrant server.
- Tables are created at startup. There are no database migrations yet.

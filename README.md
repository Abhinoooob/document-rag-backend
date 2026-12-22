# Document RAG Backend

Upload a PDF or text file, and this API makes it searchable by meaning.

It reads the text, splits it into small pieces, turns each piece into an embedding (a list of numbers
that represents its meaning), and stores the result. That is the groundwork for a chatbot that answers
questions from your own documents, a technique known as RAG (retrieval-augmented generation).

## Where the project stands

- [x] **Document ingestion API:** upload, text extraction, chunking, embeddings and storage
- [ ] **Conversational API:** ask questions over several turns, with chat memory in Redis
- [ ] **Interview booking:** collect a name, email, date and time through the chat

So today you can add, inspect and delete documents. You can't chat with them yet.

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

## Get started

You need Python 3.12 or newer. You don't need an API key, Docker or a database server.

```powershell
git clone https://github.com/Abhinoooob/document-rag-backend.git
cd document-rag-backend
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
uvicorn app.main:app --reload
```

On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate` instead.

Now open http://127.0.0.1:8000/docs and try an upload from the browser. The first one takes a little
longer, because it downloads the embedding model (about 65 MB) into `data/models`.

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
| Vector store | Qdrant, running inside the app | A Qdrant server or Qdrant Cloud |
| Metadata | SQLite | PostgreSQL |

The defaults keep setup short: everything runs on your own machine. To switch, copy `.env.example` to
`.env` and edit it:

- **OpenAI:** set `EMBEDDING_PROVIDER=openai` and `OPENAI_API_KEY`.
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
  embeddings/     Turns text into vectors (local model or OpenAI)
  vectorstore/    Saves and searches vectors in Qdrant
  db/             Tables and queries for the metadata
  core/           Settings and errors
tests/            Automated tests
```

New here? Start with `ingest` in `app/ingestion/service.py`. It calls every step in order.

The embedding model and the vector store each sit behind a small interface (`base.py`). To add another
provider, implement that interface and register it in `factory.py`.

## Run the checks

```powershell
pytest
mypy app tests
ruff check .
```

The tests need no internet connection, because they use a small stand-in for the embedding model.

## Good to know

- Scanned PDFs are rejected, because they contain pictures of text and there is no OCR yet.
- There is no login. Don't put the API on the public internet as it is.
- Uploading the same file twice stores it twice.
- The built-in Qdrant works with one server process. To run several workers, use a Qdrant server.
- Tables are created at startup. There are no database migrations yet.

# Project guide

This file explains what the project does, how it works inside, and why it is built this way. It assumes
no knowledge of AI or backends. For installation, see the [README](../README.md).

## Summary

The project is a backend: a program without screens that other programs use through web addresses. It has
two APIs.

1. **Document ingestion API.** You upload a PDF or text file. It reads the text, cuts it into pieces,
   turns each piece into numbers that represent its meaning, and stores everything.
2. **Conversational RAG API.** You send chat messages. It answers questions from your documents,
   remembers the conversation, and can book an interview.

## The main idea: RAG

A large language model (LLM) writes well, but it has never seen your private documents. If you ask about
them, it may guess, and a guess can sound just as confident as a fact.

RAG, or retrieval-augmented generation, solves this in two steps:

1. **Retrieval:** find the parts of your documents that match the question.
2. **Generation:** give those parts to the LLM and ask it to answer only from them.

It is like an open-book exam. The LLM doesn't need to remember your document, because the right page is
put in front of it.

## Embeddings: how a computer compares meaning

An embedding is a list of numbers that represents the meaning of a text. This project's model makes 384
numbers for every text, long or short. Texts with similar meanings get similar numbers.

That is why "When do I pay the bill?" can find "Invoices are due within thirty days", although the
important words differ. A search for matching words would miss it.

## Part 1: what happens when you upload a file

```mermaid
flowchart LR
    A[PDF or text file] --> B[Extract text]
    B --> C[Cut into chunks]
    C --> D[Turn chunks into embeddings]
    D --> E[(Qdrant: embeddings and text)]
    D --> F[(SQLite: file details and chunks)]
```

| Step | What happens | Code |
| --- | --- | --- |
| Receive | Checks the file size and the chosen settings | `app/api/documents.py` |
| Extract | Reads the text and remembers where each PDF page starts | `app/ingestion/extraction.py` |
| Chunk | Cuts the text with the strategy you chose | `app/ingestion/chunking.py` |
| Embed | Turns every chunk into 384 numbers | `app/embeddings/` |
| Store | Saves to both databases | `app/ingestion/service.py` |

**Why cut the text?** One embedding for a long document would mix all its topics together. A small chunk
has one clear topic, so the search can find the exact passage.

**Why two strategies?** `fixed_size` cuts after a set number of characters. It is simple and works on any
text, but may cut a sentence in half. `sentence` keeps sentences whole, which suits normal writing.

**Why overlap?** Neighbouring chunks repeat a little text, so an idea on the border isn't lost.

**Why two databases?** They answer different questions. Qdrant answers "Which text is similar to this?"
SQLite answers "Which files do I have, and what are their details?"

## Part 2: what happens when you send a chat message

```mermaid
flowchart TD
    A[Your message] --> B[Read earlier messages from Redis]
    B --> C[LLM: what does the user want?]
    C -->|A question| D[Search Qdrant for matching chunks]
    D --> E[LLM: answer from these chunks]
    C -->|An interview| F[Code checks the details]
    F -->|Something is missing| G[Ask for it]
    F -->|All details are there| H[Ask for confirmation]
    F -->|You confirmed| I[(Save the booking in SQLite)]
    C -->|Small talk| J[LLM: short reply]
    E --> K[Save both messages in Redis]
    G --> K
    H --> K
    I --> K
    J --> K
```

The first LLM call does not answer you. It fills in a small form: what you want, the question rewritten to
make sense by itself, and any booking details. The rest of the code uses that form to decide what to do.

### Memory and the session ID

An LLM forgets everything between two calls. To hold a conversation, the program has to send it the
earlier messages each time. Redis stores those messages, because it is very fast and can delete old
conversations by itself.

The `session_id` is the name of one conversation. The API creates it with your first message, and you send
it back with the next ones. Without it, every message starts a new conversation.

### Follow-up questions

Suppose you ask "Who is planning the office move?" and then "When does it start?" Searching for "When does
it start?" finds nothing useful, because nobody knows what "it" is. So the LLM first rewrites the question
as "When does the office move start?", and the search uses that.

### Citations

Each chunk given to the LLM has a number, and the answer cites it, such as `[1]`. The response lists the
same chunks under `sources`, so you can check the answer yourself. **If `sources` is empty, the answer did
not come from your documents.**

### Booking an interview

The LLM and the code have different jobs here:

| The LLM | The code |
| --- | --- |
| Understands "tomorrow at 3 pm" and turns it into a date and time | Checks that the date is not in the past |
| Finds the name and email in the sentence | Checks that the email address is valid |
| Recognizes "yes" and "cancel" | Saves only after you have seen all details and agreed |

LLMs sometimes make mistakes, so the LLM never saves anything by itself.

## The tools and why they were chosen

| Tool | Its job | Why this one |
| --- | --- | --- |
| FastAPI | Receives requests and sends responses | Checks input by itself and creates a test page |
| pypdf | Reads text from PDFs | Simple and written in Python |
| FastEmbed | Makes embeddings | Free, and runs on your own computer |
| Qdrant | Stores and searches embeddings | Can run inside the app, or as a server later |
| SQLite | Stores file details, chunks and bookings | One file, no installation. PostgreSQL also works |
| Redis | Stores chat memory | Fast, and deletes old chats by itself |
| Groq | Runs the LLM, `gpt-oss-120b` | Has a free plan, and other providers fit the same code |

## Ideas in the code worth learning

- **One job per file.** Reading PDFs, chunking and saving are separate, so you can change one without
  breaking the others.
- **Interfaces.** `base.py` files say what a part must do, not how. That is why the LLM could be switched
  from Gemini to Groq by changing only settings.
- **Settings outside the code.** Keys and addresses are in `.env`, which is never uploaded to GitHub.
- **Dependency injection.** The app creates the databases and models once and hands them to the functions
  that need them. Tests can hand over small stand-ins instead.
- **Cleaning up after a failure.** If a document can't be saved in one database, it is removed from the
  other.
- **Type annotations.** `text: str` or `-> list[Span]` say what goes in and comes out, so a tool can find
  mistakes before the program runs.

## Problems met on the way, and what they teach

| Problem | Fix | Lesson |
| --- | --- | --- |
| Gemini's free tier refused the request, and the error didn't say why | The provider's reason is now written to the server log | Good error messages save hours |
| "Explain the second one" was treated as small talk, so the LLM invented an explanation | Such messages now search the documents | A confident answer can be wrong, so check the sources |
| The model cited sources as `【1†L1-L4】` | The code turns that into `[1]` | Models have habits that the code must handle |
| Cancelling a saved interview answered "No booking was saved" | The reply now says that saved bookings can't be cancelled in the chat | Test the unusual paths, not only the normal one |

## What it doesn't do

- It has no login, so it should not be on the public internet as it is.
- It can't read scanned PDFs, because those contain pictures of text.
- It doesn't check whether an interview time is already taken, and it sends no emails.
- A saved booking can't be changed or cancelled through the API.

These are good next steps if the project continues.

## Explaining the project in one minute

> It is a FastAPI backend with two APIs. The first takes PDF and text files, splits them with one of two
> chunking strategies, creates embeddings, and stores them in Qdrant, with metadata in a SQL database. The
> second is a conversational RAG API. It keeps chat memory in Redis, rewrites follow-up questions so they
> can be searched, and answers from the retrieved passages with citations. It also books interviews: the
> LLM extracts the details, and the code validates them and saves the booking after the user confirms.

### Questions you may be asked

- **Why not send the whole document to the LLM?** It costs more, is slower, may not fit, and makes it
  harder to see where an answer came from.
- **What does "custom RAG" mean here?** The search, the prompts and the order of the steps are written in
  this project. It doesn't use a ready-made chain such as LangChain's `RetrievalQAChain`.
- **What if the document doesn't contain the answer?** The LLM is told to say so. This makes guessing much
  less likely, but not impossible, which is why the sources are shown.
- **Why ask for confirmation before booking?** The LLM can misread a detail. The user sees everything
  before it is saved.

## Where to start reading the code

1. `app/ingestion/service.py`: the `ingest` function runs every step of an upload.
2. `app/chat/service.py`: the `send` function handles every chat message.
3. `app/chat/prompts.py`: the exact instructions the LLM receives.
4. `app/chat/booking.py`: the booking rules, in plain Python.
5. `tests/`: short examples of how each part should behave.

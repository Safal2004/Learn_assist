# How to Use the RAG AI Teaching Assistant

## Step 1 - Add Videos
Place all lecture videos inside the `videos/` folder.

## Step 2 - Convert Videos to Audio
Run:

```bash
python video_to_mp3.py
```

## Step 3 - Generate Transcripts
Run:

```bash
python mp3_to_json.py
```

This creates JSON transcript files for all videos.

## Step 4 - Create Chunks and Embeddings
Run:

```bash
python preprocess_jsons.py
```

Then run:

```bash
python embedding.py
```

This prepares the transcript chunks and generates embeddings for retrieval.

## Step 5 - Ask Questions
Run:

```bash
python process_incoming.py
```

Type your question in the terminal. The application retrieves the most relevant lecture content and uses Gemini to generate an answer along with the corresponding timestamp.

Folder Structure-

rag-based_ai_Teaching_Assistant-GeminiAI
│
├── videos/                 # Input lecture videos
├── audio/                  # Generated audio files
├── json/                   # Raw transcripts
├── processed_json/         # Chunked transcripts
├── embeddings/             # Stored embeddings
│
├── video_to_mp3.py
├── listingaudios.py
├── mp3_to_json.py
├── preprocess_jsons.py
├── process_incoming.py
├── embedding.py
├── inference.py
│
├── requirements.txt
└── README.md
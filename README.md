# Azure Retrieval-Augmented Generation (RAG) Demo

A concise .NET 9 console application showing Retrieval-Augmented Generation using:

- Azure AI Search (vector index + similarity retrieval)
- Azure OpenAI (embeddings + chat completion)

## Architecture
1. Ingest: Load local `.txt` files, chunk text, generate embeddings with Azure OpenAI.
2. Index: Store chunks + embeddings in an Azure AI Search vector index.
3. Retrieve: For a user question, generate its embedding and perform vector similarity search.
4. Generate: Call Azure OpenAI chat model with retrieved passages as grounding context.

## Prerequisites
- .NET 9 SDK
- Azure resources:
  - Azure AI Search service
  - Azure OpenAI resource with deployed models:
    - Embedding model (e.g. `text-embedding-3-small` or large)
    - Chat model (e.g. `gpt-4o-mini`) deployed under a deployment name
- Admin keys for both services

## Environment Variables
Set before running:
```
AZURE_SEARCH_ENDPOINT=https://<search-name>.search.windows.net
AZURE_SEARCH_API_KEY=<search-admin-key>
AZURE_OPENAI_ENDPOINT=https://<openai-resource>.openai.azure.com
AZURE_OPENAI_API_KEY=<openai-key>
AZURE_OPENAI_EMBED_MODEL=<embedding-deployment-name>
AZURE_OPENAI_CHAT_MODEL=<chat-deployment-name>
RAG_INDEX_NAME=rag-demo (optional)
EMBEDDING_DIMENSIONS=1536 (or 3072 depending on model)
```

## Run
```
dotnet build
dotnet run
```
Enter questions interactively. Example:
```
Q> What is RAG?
A> Retrieval-Augmented Generation combines search over indexed content with a generative model to produce grounded answers.
```

## Adding Content
Place additional `.txt` files in the `data/` folder (auto-created on first run). Delete the index or change its name to re-ingest.

## Key Code Highlights
- Index creation: `SearchIndex` with vector field `embedding`.
- Embeddings: `GetEmbeddingsAsync` from Azure OpenAI.
- Vector search: `QueryVector` added to `SearchOptions.VectorSearch.Queries`.
- Grounded answer: Passages concatenated and sent as part of a user message.

## Extending
- Add filters (e.g. metadata fields) for hybrid retrieval.
- Add caching layer for embeddings.
- Switch to multi-turn chat maintaining prior grounding.
- Add Azure Monitor or App Insights for telemetry.
using Azure;
using Azure.AI.OpenAI;
using Azure.Search.Documents;
using Azure.Search.Documents.Indexes;
using Azure.Search.Documents.Indexes.Models;
using Azure.Search.Documents.Models;

class Chunk
{
    public string Id { get; set; } = Guid.NewGuid().ToString("N");
    public string Content { get; set; } = string.Empty;
    public float[] Embedding { get; set; } = Array.Empty<float>();
}

class RagDemo
{
    private readonly string _searchEndpoint = GetEnv("AZURE_SEARCH_ENDPOINT");
    private readonly string _searchApiKey = GetEnv("AZURE_SEARCH_API_KEY");
    private readonly string _aoaiEndpoint = GetEnv("AZURE_OPENAI_ENDPOINT");
    private readonly string _aoaiApiKey = GetEnv("AZURE_OPENAI_API_KEY");
    private readonly string _embedModel = GetEnv("AZURE_OPENAI_EMBED_MODEL");
    private readonly string _chatModel = GetEnv("AZURE_OPENAI_CHAT_MODEL");
    private readonly string _indexName = Environment.GetEnvironmentVariable("RAG_INDEX_NAME") ?? "rag-demo";
    private readonly int _embeddingDimensions = int.TryParse(Environment.GetEnvironmentVariable("EMBEDDING_DIMENSIONS"), out var d) ? d : 1536;

    private readonly OpenAIClient _openAi;
    private readonly SearchIndexClient _indexClient;
    private readonly SearchClient _searchClient;

    public RagDemo()
    {
        _openAi = new OpenAIClient(new Uri(_aoaiEndpoint), new AzureKeyCredential(_aoaiApiKey));
        _indexClient = new SearchIndexClient(new Uri(_searchEndpoint), new AzureKeyCredential(_searchApiKey));
        _searchClient = new SearchClient(new Uri(_searchEndpoint), _indexName, new AzureKeyCredential(_searchApiKey));
    }

    public async Task RunAsync()
    {
        Console.WriteLine("== Azure RAG Demo ==");
        await EnsureIndexAsync();
        await IngestIfEmptyAsync();

        Console.WriteLine("Enter a question (or blank to exit):\n");
        while (true)
        {
            Console.Write("Q> ");
            var question = Console.ReadLine();
            if (string.IsNullOrWhiteSpace(question)) break;
            var answer = await AnswerAsync(question);
            Console.WriteLine("\nA> " + answer + "\n");
        }
    }

    private async Task EnsureIndexAsync()
    {
        try
        {
            _ = await _indexClient.GetIndexAsync(_indexName);
            Console.WriteLine($"Index '{_indexName}' exists.");
        }
        catch (RequestFailedException ex) when (ex.Status == 404)
        {
            Console.WriteLine($"Creating index '{_indexName}'...");
            var fields = new List<SearchField>
            {
                new SimpleField("id", SearchFieldDataType.String) { IsKey = true },
                new SearchableField("content"),
                new SearchField("embedding", SearchFieldDataType.Collection(SearchFieldDataType.Single))
                {
                    IsSearchable = true,
                    VectorSearchDimensions = _embeddingDimensions,
                    // Associate with vector profile
                    VectorSearchProfileName = "vector-profile"
                }
            };

            var index = new SearchIndex(_indexName, fields)
            {
                VectorSearch = new VectorSearch()
            };
            index.VectorSearch.Algorithms.Add(new HnswAlgorithmConfiguration("hnsw-config"));
            index.VectorSearch.Profiles.Add(new VectorSearchProfile("vector-profile", "hnsw-config"));
            await _indexClient.CreateIndexAsync(index);
            Console.WriteLine("Index created.");
        }
    }

    private async Task IngestIfEmptyAsync()
    {
        var count = await _searchClient.GetDocumentCountAsync();
        if (count > 0)
        {
            Console.WriteLine($"Index already has {count} documents. Skipping ingestion.");
            return;
        }

        var dataDir = Path.Combine(AppContext.BaseDirectory, "data");
        if (!Directory.Exists(dataDir))
        {
            Directory.CreateDirectory(dataDir);
            File.WriteAllText(Path.Combine(dataDir, "sample.txt"), "Azure AI Search enables indexing, querying, and vector similarity search across your content. Azure OpenAI provides powerful foundation models including GPT and embeddings. Retrieval-Augmented Generation combines search with generation to produce grounded answers.");
        }

        Console.WriteLine("Ingesting documents and generating embeddings...");
        var chunks = new List<Chunk>();
        foreach (var file in Directory.GetFiles(dataDir, "*.txt"))
        {
            var text = await File.ReadAllTextAsync(file);
            chunks.AddRange(SplitIntoChunks(text, 800));
        }

        foreach (var chunk in chunks)
        {
            chunk.Embedding = await GetEmbeddingAsync(chunk.Content);
        }

        var batch = new IndexDocumentsBatch<SearchDocument>();
        foreach (var c in chunks)
        {
            var doc = new SearchDocument
            {
                ["id"] = c.Id,
                ["content"] = c.Content,
                ["embedding"] = c.Embedding
            };
            batch.Actions.Add(IndexDocumentsAction.Upload(doc));
        }
        await _searchClient.IndexDocumentsAsync(batch);
        Console.WriteLine($"Uploaded {chunks.Count} chunks.");
    }

    // Fallback retrieval: pull docs then compute cosine similarity locally (works even if SDK vector query helpers differ).
    private async Task<string> AnswerAsync(string question)
    {
        var questionEmbedding = await GetEmbeddingAsync(question);
        var options = new SearchOptions { Size = 50 };
        options.Select.Add("id");
        options.Select.Add("content");
        options.Select.Add("embedding");
        var results = await _searchClient.SearchAsync<SearchDocument>("*", options);
        var scored = new List<(double score, string content)>();
        await foreach (var r in results.Value.GetResultsAsync())
        {
            if (r.Document.TryGetValue("embedding", out var embObj) && embObj is IEnumerable<object> raw)
            {
                var emb = raw.Select(o => Convert.ToDouble(o)).ToArray();
                var sim = Cosine(questionEmbedding.Select(f => (double)f).ToArray(), emb);
                scored.Add((sim, r.Document.GetString("content")));
            }
        }
        var passages = scored.OrderByDescending(s => s.score).Take(5).Select(p => p.content).ToList();
        var grounding = string.Join("\n---\n", passages.Select(p => Truncate(p, 500)));

        var chatOptions = new ChatCompletionsOptions
        {
            Temperature = 0.2f,
            MaxTokens = 512,
            DeploymentName = _chatModel
        };
        chatOptions.Messages.Add(new ChatRequestSystemMessage("You are an AI assistant. Use ONLY the provided passages to answer. If unsure, say you don't know."));
        chatOptions.Messages.Add(new ChatRequestUserMessage($"Question: {question}\n\nPassages:\n{grounding}"));

        var response = await _openAi.GetChatCompletionsAsync(chatOptions);
        return response.Value.Choices[0].Message.Content.Trim();
    }

    private async Task<float[]> GetEmbeddingAsync(string input)
    {
        var options = new EmbeddingsOptions(_embedModel, new List<string> { input });
        var resp = await _openAi.GetEmbeddingsAsync(options);
        return resp.Value.Data[0].Embedding.ToArray();
    }

    private static double Cosine(double[] a, double[] b)
    {
        var min = Math.Min(a.Length, b.Length);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < min; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
        return dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-8);
    }

    private static IEnumerable<Chunk> SplitIntoChunks(string text, int maxChars)
    {
        for (int i = 0; i < text.Length; i += maxChars)
        {
            yield return new Chunk { Content = text.Substring(i, Math.Min(maxChars, text.Length - i)) };
        }
    }

    private static string Truncate(string s, int max) => s.Length <= max ? s : s.Substring(0, max);
    private static string GetEnv(string name) => Environment.GetEnvironmentVariable(name) ?? throw new InvalidOperationException($"Missing env var {name}");
}

public class Program
{
    public static async Task Main(string[] args)
    {
        try
        {
            var demo = new RagDemo();
            await demo.RunAsync();
        }
        catch (Exception ex)
        {
            Console.WriteLine("Error: " + ex.Message);
        }
    }
}

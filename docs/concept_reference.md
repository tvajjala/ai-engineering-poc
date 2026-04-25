# AI Engineering Quick Reference

## Prompt Engineering Patterns

| Pattern | When to Use | Token Cost | Accuracy |
|---------|-------------|-----------|---------|
| Zero-shot | Simple, well-known tasks | Low | Medium |
| Few-shot | When output format matters | Low+examples | High |
| Chain-of-Thought | Math, logic, multi-step | High (3×) | Very High |
| ReAct | Tool use, external data | High | Very High |
| Structured Output | Machine-readable responses | Low | Depends on schema |

## LangChain LCEL Quick Reference

```python
# Basic chain
chain = prompt | llm | output_parser

# With passthrough (preserve input)
chain = RunnablePassthrough.assign(key=sub_chain) | next_prompt | llm

# With fallback
safe_chain = chain.with_fallbacks([backup_chain])

# With retry
reliable_chain = chain.with_retry(stop_after_attempt=3)

# Streaming
for chunk in chain.stream(input): print(chunk, end="")

# Async
result = await chain.ainvoke(input)

# Batch
results = chain.batch([input1, input2, input3])
```

## Vector DB Selection Guide

```
Use ChromaDB when:    Local dev, metadata filtering needed, <5M vectors
Use FAISS when:       Maximum speed, in-memory, no metadata filter needed
Use Pinecone when:    Managed cloud, serverless scale, teams
Use Qdrant when:      Open source, production, complex filtering
Use pgvector when:    Already using PostgreSQL
```

## Chunking Reference

```python
# Recommended default
RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=100)

# For code
RecursiveCharacterTextSplitter.from_language(Language.PYTHON, chunk_size=512)

# For markdown with headers
MarkdownHeaderTextSplitter(headers_to_split_on=[("#","H1"),("##","H2")])

# Token-exact (for prompt budget management)
TokenTextSplitter(chunk_size=256, chunk_overlap=50)
```

## Embedding Model Reference

| Model | Dims | Cost | Speed | Quality |
|-------|------|------|-------|---------|
| all-MiniLM-L6-v2 (local) | 384 | FREE | Fast | Good |
| all-mpnet-base-v2 (local) | 768 | FREE | Medium | Better |
| text-embedding-3-small | 1536 | $0.02/M | Fast (API) | Great |
| text-embedding-3-large | 3072 | $0.13/M | Fast (API) | Best |

## RAG Retrieval Types

```python
# Basic similarity
retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# MMR (Maximal Marginal Relevance) — diverse results, less redundancy
retriever = vs.as_retriever(search_type="mmr", search_kwargs={"k": 4, "fetch_k": 20})

# With score threshold — only return above a minimum relevance
retriever = vs.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.7}
)

# With metadata filter
retriever = vs.as_retriever(search_kwargs={"k": 4, "filter": {"domain": "networking"}})
```

## Token Cost Quick Reference (April 2025)

| Model | Input $/M | Output $/M | Notes |
|-------|-----------|-----------|-------|
| claude-haiku-3-5 | $0.25 | $1.25 | Best cheap option |
| claude-sonnet-4 | $3.00 | $15.00 | Best balanced |
| gpt-4o-mini | $0.15 | $0.60 | Cheapest quality |
| gpt-4o | $2.50 | $10.00 | OpenAI best |
| text-embedding-3-small | $0.02/M | — | Embed only |
| all-MiniLM-L6-v2 | FREE | — | Local only |

## Memory Types

| Type | Use Case | Token Growth | Best For |
|------|----------|-------------|---------|
| BufferMemory | Short conversations | Linear | Dev/testing |
| BufferWindowMemory(k=5) | Production chat | Capped at k turns | Most prod use cases |
| SummaryMemory | Long conversations | Slow (summarised) | Long sessions |
| TokenBufferMemory | Budget-constrained | Capped at N tokens | Strict cost control |

## Cost Optimisation Priority Order

```
1. Measure actual token usage first (tiktoken.encode())
2. Trim system prompts (remove padding, be specific)
3. Implement RAG (send 3 chunks, not full corpus)
4. Enable prompt caching (Anthropic: cache_control: ephemeral)
5. Route to cheap model for simple queries
6. Semantic cache for repeat-heavy workloads
7. Stream + cancel early on bad outputs
8. Batch non-realtime calls
```

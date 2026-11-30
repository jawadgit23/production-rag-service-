"""Source text for the sample evaluation corpus (12 AI/programming documents).

Each document is a list of (heading, paragraphs|table). The generator renders
PDFs and DOCX files from this, so the golden dataset can reference exact phrases.
"""
CORPUS = [
 {"file": "rag_fundamentals.pdf", "title": "RAG Fundamentals", "sections": [
  ("What is RAG", ["Retrieval-Augmented Generation (RAG) combines a retrieval system with a language model. Instead of relying only on what the model memorized during training, a RAG system fetches relevant passages from an external document collection and supplies them to the model as context. The term was introduced in 2020 by Patrick Lewis and colleagues at Facebook AI Research."]),
  ("Two workflows", ["A RAG application has two independent workflows. The ingestion workflow extracts text, splits it into chunks, embeds each chunk and stores the vectors. The query workflow embeds the user question, retrieves the most similar chunks and asks the model to answer using only that evidence."]),
  ("Why use RAG", ["RAG reduces hallucinations because answers are grounded in retrieved text. It allows knowledge to be updated by changing documents instead of retraining, and it makes answers traceable through citations."])]},
 {"file": "chunking_guide.docx", "title": "Chunking Guide", "sections": [
  ("Chunk size", ["A common starting point for chunk size is between 500 and 800 tokens. Chunks that are too small lose context, while chunks that are too large mix unrelated topics and dilute the embedding."]),
  ("Overlap", ["Overlap of 10 to 15 percent between consecutive chunks helps preserve sentences that fall on a boundary. For a 700 token chunk this means roughly 70 to 100 tokens of overlap."]),
  ("Splitting methods", {"table": [["Method", "Description", "Best for"],
     ["Fixed-size", "splits the text every N tokens", "simple logs"],
     ["Recursive", "tries headings, then paragraphs, then sentences", "general documents"],
     ["Semantic", "splits where the topic changes", "long essays"]]})]},
 {"file": "legacy_chunking_notes.pdf", "title": "Legacy Chunking Notes (2021)", "sections": [
  ("Older guidance", ["Older guidance from 2021 recommends an overlap of 25 percent between consecutive chunks and a fixed chunk size of 256 tokens. This guidance predates modern long-context embedding models."])]},
 {"file": "embeddings_and_vectors.pdf", "title": "Embeddings and Vectors", "sections": [
  ("Embedding models", ["An embedding model maps text to a dense vector so that texts with similar meaning are close together. The model all-MiniLM-L6-v2 produces vectors with 384 dimensions, while OpenAI text-embedding-3-small produces 1536 dimensions by default."]),
  ("Cosine similarity", ["Cosine similarity measures the angle between two vectors and ranges from -1 to 1. A higher value means the vectors point in a more similar direction. Cosine similarity is not a probability of correctness."]),
  ("Consistency", ["Documents and queries must be embedded with the same model. If the embedding model is changed, every stored chunk has to be re-embedded."])]},
 {"file": "vector_databases.docx", "title": "Vector Databases", "sections": [
  ("Qdrant", ["Qdrant is an open source vector database written in Rust. It stores a payload alongside every vector and supports filtering on payload fields during search.", "Qdrant uses the HNSW algorithm, Hierarchical Navigable Small World graphs, for approximate nearest neighbour search."]),
  ("Other options", ["FAISS is a similarity search library created by Meta. It is fast but is a library rather than a database, so persistence and metadata filtering must be built by the developer. Pinecone is a fully managed hosted vector database."])]},
 {"file": "agentic_ai_overview.pdf", "title": "Agentic AI Overview", "sections": [
  ("Agents", ["An AI agent is a system in which a language model decides which actions to take to reach a goal. Agents typically run in a loop: observe the state, reason about the next step, act by calling a tool, and observe the result."]),
  ("ReAct", ["The ReAct pattern interleaves reasoning traces with actions. It was proposed in 2022 by Yao and colleagues."]),
  ("Memory", ["Agent memory is divided into short-term memory, which is the current conversation context, and long-term memory, which is stored externally such as in a vector database."])]},
 {"file": "langgraph_notes.docx", "title": "LangGraph Notes", "sections": [
  ("Graphs", ["LangGraph is a library for building stateful agent workflows as graphs. Each node is a function that reads and updates a shared state, and edges define which node runs next.", "Conditional edges let the graph choose the next node based on the state, which makes loops and branching possible."]),
  ("Persistence", ["LangGraph supports checkpointers that persist the state after each step, enabling human-in-the-loop approval and resuming interrupted runs."])]},
 {"file": "python_basics.pdf", "title": "Python Basics", "sections": [
  ("Data structures", ["A list is mutable, so items can be added or changed after creation. A tuple is immutable and cannot be changed once created. Dictionaries store key-value pairs and keys must be hashable."]),
  ("Decorators", ["A decorator is a function that wraps another function to extend its behaviour without modifying its code. It is applied with the @ syntax above the function definition."]),
  ("The GIL", ["The Global Interpreter Lock (GIL) in CPython allows only one thread to execute Python bytecode at a time, so CPU-bound programs use multiprocessing for true parallelism."])]},
 {"file": "python_async.docx", "title": "Python Async", "sections": [
  ("asyncio basics", ["asyncio is the standard library module for asynchronous programming. A function declared with async def returns a coroutine and runs only when awaited or scheduled on the event loop."]),
  ("Concurrency tools", ["asyncio.gather runs several awaitables concurrently and returns their results in order. It suits I/O-bound work such as calling external APIs.", "An asyncio.Semaphore limits how many tasks may run at the same time, which is useful to respect API rate limits."])]},
 {"file": "fastapi_guide.pdf", "title": "FastAPI Guide", "sections": [
  ("Overview", ["FastAPI is a modern Python web framework built on Starlette for the web parts and Pydantic for data validation. It generates interactive OpenAPI documentation automatically at the /docs path."]),
  ("Uploads and dependencies", ["File uploads use the UploadFile class and multipart/form-data. Dependency injection with Depends shares logic such as authentication across routes."]),
  ("Validation errors", ["FastAPI returns HTTP 422 Unprocessable Entity when request data fails Pydantic validation."])]},
 {"file": "llm_prompting.docx", "title": "LLM Prompting", "sections": [
  ("Temperature", ["Temperature controls randomness in generation. A temperature of 0 makes output nearly deterministic, which is preferred for factual question answering."]),
  ("Prompting styles", ["Few-shot prompting includes a few worked examples in the prompt, while zero-shot prompting gives only the instruction. Chain-of-thought prompting asks the model to reason step by step."]),
  ("Prompt injection", ["Prompt injection is an attack where text inside the input tries to override the system instructions. Documents retrieved for RAG must be treated as untrusted data, and delimiters help separate them from instructions."])]},
 {"file": "evaluation_metrics.pdf", "title": "Evaluation Metrics", "sections": [
  ("Retrieval metrics", ["Hit Rate at K is the fraction of queries for which at least one relevant item appears in the top K results. Recall at K is the fraction of all relevant items found in the top K."]),
  ("MRR", ["Mean Reciprocal Rank (MRR) averages 1 divided by the rank of the first relevant result across all queries. If the first relevant chunk is ranked third, its reciprocal rank is one third."]),
  ("RAGAS", ["RAGAS is an evaluation framework whose metrics include faithfulness, answer relevancy, context precision and context recall. Faithfulness checks whether every claim in the answer is supported by the retrieved context."])]},
]

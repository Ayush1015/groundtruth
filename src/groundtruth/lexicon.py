"""Technology lexicon.

Two jobs: pull requirement keywords out of a job description, and give the
verifier a canonical name for a technology so that "Postgres" in a claim and
"PostgreSQL" in the evidence are not treated as different things.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# canonical -> surface forms, longest first at match time
TECH: Dict[str, List[str]] = {
    "python": ["python", "python3"],
    "fastapi": ["fastapi", "fast api"],
    "django": ["django"],
    "flask": ["flask"],
    "node": ["node.js", "nodejs", "node"],
    "typescript": ["typescript", "ts"],
    "javascript": ["javascript", "js"],
    "react": ["react", "react.js", "reactjs"],
    "next.js": ["next.js", "nextjs"],
    "vue": ["vue", "vue.js"],
    "postgresql": ["postgresql", "postgres", "pgsql"],
    "mysql": ["mysql"],
    "sqlite": ["sqlite"],
    "redis": ["redis"],
    "mongodb": ["mongodb", "mongo"],
    "sql": ["sql"],
    "docker": ["docker", "dockerfile", "docker-compose", "docker compose"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform"],
    "aws": ["aws", "amazon web services"],
    "gcp": ["gcp", "google cloud"],
    "azure": ["azure"],
    "gemini": ["gemini", "google gemini", "generative language api"],
    "openai": ["openai", "gpt-4", "gpt4", "chatgpt api"],
    "langchain": ["langchain"],
    "langgraph": ["langgraph", "lang graph"],
    "llamaindex": ["llamaindex", "llama index"],
    "crewai": ["crewai", "crew ai"],
    "autogen": ["autogen"],
    "mcp": ["mcp", "model context protocol"],
    "rag": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    "embeddings": ["embeddings", "embedding model", "sentence-transformers"],
    "vector-db": ["vector database", "vector databases", "vector store", "faiss", "pinecone",
                  "chroma", "qdrant", "weaviate", "pgvector", "milvus"],
    "llm-eval": ["llm evaluation", "eval harness", "golden set", "hallucination", "evals"],
    "pytest": ["pytest", "py.test"],
    "vitest": ["vitest"],
    "jest": ["jest"],
    "unit-testing": ["unit test", "unit tests", "unit testing", "test coverage"],
    "ci": ["ci", "ci/cd", "continuous integration", "github actions", "gitlab ci", "jenkins"],
    "git": ["git", "github", "gitlab", "version control"],
    "cmake": ["cmake"],
    "catch2": ["catch2", "catch 2"],
    "gtest": ["googletest", "gtest"],
    "c++": ["c++", "cpp", "cplusplus"],
    "c": ["c"],
    "java": ["java"],
    "go": ["golang"],
    "rust": ["rust"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "numpy": ["numpy"],
    "pandas": ["pandas"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow"],
    "zod": ["zod"],
    "express": ["express.js", "expressjs", "express"],
    "graphql": ["graphql"],
    "rest": ["restful", "rest api", "rest apis", "rest endpoints", "rest endpoint"],
    "grpc": ["grpc"],
    "kafka": ["kafka"],
    "spark": ["spark", "pyspark"],
    "airflow": ["airflow"],
    "mlflow": ["mlflow"],
    "prometheus": ["prometheus"],
    "grafana": ["grafana"],
    "linux": ["linux", "unix", "bash", "shell scripting"],
    "tcp-ip": ["tcp/ip", "tcp", "udp", "sockets", "epoll", "networking"],
    "websockets": ["websocket", "websockets"],
    "jwt": ["jwt", "oauth", "oauth2"],
    "hmac": ["hmac", "webhook signature", "signature verification"],
    "ssrf": ["ssrf", "server-side request forgery"],
    "owasp": ["owasp", "secure coding", "security review"],
    "concurrency": ["concurrency", "concurrent", "thread pool", "threads", "multithreading",
                    "async", "race condition", "locking"],
    "observability": ["observability", "logging", "tracing", "metrics"],
    "microservices": ["microservices", "microservice"],
    "serverless": ["serverless", "lambda functions", "faas"],
    "system-design": ["system design", "distributed systems", "scalability", "scaling"],
    "data-structures": ["data structures", "algorithms", "dsa", "complexity"],
    "os-concepts": ["operating systems", "operating system", "process scheduling", "memory management"],
    "oop": ["object-oriented", "object oriented", "oop", "solid principles"],
    "agile": ["agile", "scrum", "kanban"],
    "code-review": ["code review", "code reviews", "pull request review"],
    "llm-api": ["llm api", "llm apis", "llm integration", "openai api", "model api",
                "prompt engineering", "llm"],
}

# Surface forms that mean a technology without containing its canonical name.
_ALIASES: Dict[str, str] = {}
for canonical, forms in TECH.items():
    if canonical in forms:
        _ALIASES[canonical] = canonical
    for form in forms:
        _ALIASES[form] = canonical

_ALL_FORMS: List[Tuple[str, str]] = sorted(
    ((form, canonical) for form, canonical in _ALIASES.items()),
    key=lambda pair: len(pair[0]),
    reverse=True,
)


def canonical(form: str) -> Optional[str]:
    key = form.lower().strip()
    return _ALIASES.get(key)


def find_tech(text: str) -> List[str]:
    """Canonical technologies mentioned in a piece of text, in order, deduped."""
    low = " " + text.lower() + " "
    found: List[str] = []
    for form, canon in _ALL_FORMS:
        if canon in found:
            continue
        pattern = r"(?<![a-z0-9+#])" + re.escape(form.strip()) + r"(?![a-z0-9+#])"
        if re.search(pattern, low):
            found.append(canon)
    return found


def tech_forms(canonical_name: str) -> List[str]:
    return TECH.get(canonical_name, [canonical_name])

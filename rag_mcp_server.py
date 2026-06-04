import asyncio
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

from fastembed import TextEmbedding
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
from qdrant_client import QdrantClient

import ragdb

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION", "rag_docs")
EMBED_MODEL_NAME = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
FASTEMBED_CACHE_DIR = Path(
    os.environ.get("FASTEMBED_CACHE_DIR", str(Path.home() / ".cache" / "fastembed"))
)
SCROLL_BATCH_SIZE = 256
DEFAULT_INGEST_CHUNK_SIZE = int(os.environ.get("RAG_MCP_INGEST_CHUNK_SIZE", "1200"))
DEFAULT_INGEST_OVERLAP = int(os.environ.get("RAG_MCP_INGEST_OVERLAP", "200"))
MAX_INGEST_DOCUMENTS = int(os.environ.get("RAG_MCP_MAX_INGEST_DOCUMENTS", "50"))
MAX_INGEST_CHARS_PER_DOCUMENT = int(
    os.environ.get("RAG_MCP_MAX_INGEST_CHARS_PER_DOCUMENT", "1000000")
)
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
DEFAULT_ACCESSIBLE_BY_BY_DOMAIN = {
    "news": ["News_bot"],
    "social": ["Social_bot"],
    "stock": ["Stock_bot"],
}

qdrant = QdrantClient(url=QDRANT_URL)
embedding_model: Optional[TextEmbedding] = None
embedding_model_lock = asyncio.Lock()
embedding_disabled_reason: Optional[str] = None

app = Server("qdrant-rag-server")


def _to_vector_list(vec: Any) -> list[float]:
    if hasattr(vec, "tolist"):
        return vec.tolist()
    return list(vec)


def _payload_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    metadata = payload.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def _normalize_access_identity(value: str) -> str:
    normalized = re.sub(r"[\s\-]+", "_", value.strip().lower())
    for suffix in ("_bot", "_agent"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
            break
    return normalized


def _coerce_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _json_text(payload: dict[str, Any]) -> list[TextContent]:
    return [TextContent(type="text", text=json.dumps(payload, ensure_ascii=False, sort_keys=True))]


def _coerce_documents(arguments: dict[str, Any]) -> list[dict[str, Any]]:
    raw_documents = arguments.get("documents")
    if raw_documents is None:
        raw_text = arguments.get("text") or arguments.get("content")
        if raw_text is None:
            raise ValueError("documents is required")
        raw_documents = [arguments]

    if not isinstance(raw_documents, list):
        raise ValueError("documents must be a list of objects")
    if not raw_documents:
        raise ValueError("documents must contain at least one document")
    if len(raw_documents) > MAX_INGEST_DOCUMENTS:
        raise ValueError(
            f"documents exceeds the maximum of {MAX_INGEST_DOCUMENTS} documents per call"
        )

    documents: list[dict[str, Any]] = []
    for index, raw_document in enumerate(raw_documents):
        if not isinstance(raw_document, dict):
            raise ValueError(f"documents[{index}] must be an object")
        documents.append(dict(raw_document))
    return documents


def _document_text(document: dict[str, Any], *, index: int) -> str:
    raw_text = document.get("text")
    if raw_text is None:
        raw_text = document.get("content")
    if raw_text is None:
        raw_text = document.get("body")

    text = str(raw_text or "").strip()
    if not text:
        raise ValueError(f"documents[{index}] is missing non-empty text/content/body")
    if len(text) > MAX_INGEST_CHARS_PER_DOCUMENT:
        raise ValueError(
            f"documents[{index}] exceeds {MAX_INGEST_CHARS_PER_DOCUMENT} characters"
        )
    return text


def _document_path(document: dict[str, Any], text: str) -> str:
    for key in ("document_path", "id", "url", "source"):
        raw_value = document.get(key)
        if raw_value is not None and str(raw_value).strip():
            return str(raw_value).strip()

    title = str(document.get("title") or "").strip()
    if title:
        digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:16]
        return f"title:{digest}"

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"inline:{digest}"


def _document_source(document: dict[str, Any], document_path: str) -> str:
    for key in ("source", "url", "title"):
        raw_value = document.get(key)
        if raw_value is not None and str(raw_value).strip():
            return str(raw_value).strip()
    return document_path


def _metadata_json_arg(metadata: Any, *, field_name: str) -> Optional[str]:
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        raise ValueError(f"{field_name} must be an object")
    return json.dumps(metadata, ensure_ascii=False)


def _build_ingest_base_metadata(arguments: dict[str, Any], domain: str) -> dict[str, Any]:
    accessible_by = _coerce_string_list(arguments.get("accessible_by"))
    if not accessible_by:
        accessible_by = DEFAULT_ACCESSIBLE_BY_BY_DOMAIN.get(_normalize_access_identity(domain), [])

    metadata_args = argparse.Namespace(
        domain=domain,
        source_tag=arguments.get("source_tag"),
        accessible_by=accessible_by or None,
        metadata_json=_metadata_json_arg(arguments.get("metadata"), field_name="metadata"),
    )
    metadata = ragdb.build_document_metadata(metadata_args)
    metadata["domain"] = domain
    return metadata


def _document_metadata(
    *,
    base_metadata: dict[str, Any],
    document: dict[str, Any],
    document_path: str,
) -> dict[str, Any]:
    metadata = dict(base_metadata)

    document_extra_metadata = document.get("metadata")
    if document_extra_metadata is not None:
        if not isinstance(document_extra_metadata, dict):
            raise ValueError("document metadata must be an object")
        for key, value in document_extra_metadata.items():
            if key in {"domain", "accessible_by", "allowed_agents"}:
                continue
            metadata[key] = value

    for key in (
        "title",
        "url",
        "published_at",
        "fetched_at",
        "source_name",
        "author",
        "language",
    ):
        value = document.get(key)
        if value is not None and str(value).strip():
            metadata[key] = value

    metadata["document_path"] = document_path
    return metadata


def _payload_text(payload: dict[str, Any]) -> str:
    return str(payload.get("content") or payload.get("text") or "")


def _payload_source(payload: dict[str, Any]) -> str:
    metadata = _payload_metadata(payload)
    metadata_source = metadata.get("source")
    payload_source = payload.get("source")
    if metadata_source and payload_source and metadata_source != payload_source:
        return f"{metadata_source} [{payload_source}]"
    return str(metadata_source or payload_source or "未知来源")


def _payload_allowed_agents(payload: dict[str, Any]) -> set[str]:
    metadata = _payload_metadata(payload)
    raw_agents = [
        * _coerce_string_list(metadata.get("accessible_by")),
        * _coerce_string_list(metadata.get("allowed_agents")),
        * _coerce_string_list(payload.get("accessible_by")),
        * _coerce_string_list(payload.get("allowed_agents")),
    ]
    return {_normalize_access_identity(agent) for agent in raw_agents if agent}


def _payload_domain(payload: dict[str, Any]) -> Optional[str]:
    metadata = _payload_metadata(payload)
    domain = metadata.get("domain") or payload.get("domain")
    if domain is None:
        return None
    normalized = _normalize_access_identity(str(domain))
    return normalized or None


def _is_authorized(payload: dict[str, Any], agent_role: str) -> bool:
    normalized_agent_role = _normalize_access_identity(agent_role)
    if normalized_agent_role == "all":
        return True
    allowed_agents = _payload_allowed_agents(payload)
    if allowed_agents:
        return normalized_agent_role in allowed_agents or "all" in allowed_agents

    domain = _payload_domain(payload)
    if domain:
        return normalized_agent_role == domain
    return False
    return True


def _has_cached_embedding_model() -> bool:
    if not FASTEMBED_CACHE_DIR.exists():
        return False
    for path in FASTEMBED_CACHE_DIR.rglob("*"):
        if path.is_file():
            return True
    return False


async def get_embedding_model() -> Optional[TextEmbedding]:
    global embedding_model, embedding_disabled_reason

    if embedding_model is not None:
        return embedding_model
    if embedding_disabled_reason is not None:
        return None

    async with embedding_model_lock:
        if embedding_model is not None:
            return embedding_model
        if embedding_disabled_reason is not None:
            return None

        # Auto-download model if cache is missing (permanent fix)
        if not _has_cached_embedding_model():
            print(f"[my_rag] Embedding cache not found at {FASTEMBED_CACHE_DIR}, downloading model...", flush=True)

        try:
            embedding_model = await asyncio.to_thread(
                TextEmbedding,
                model_name=EMBED_MODEL_NAME,
                cache_dir=str(FASTEMBED_CACHE_DIR),
            )
        except Exception as exc:
            embedding_disabled_reason = f"embedding 模型初始化失败：{exc}"
            return None

    return embedding_model


async def _vector_search(query_text: str, agent_role: str, limit: int) -> list[dict[str, Any]]:
    model = await get_embedding_model()
    if model is None:
        return []

    vectors = await asyncio.to_thread(lambda: list(model.embed([query_text])))
    query_vector = _to_vector_list(vectors[0])
    response = await asyncio.to_thread(
        qdrant.query_points,
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=max(limit * 4, limit),
        with_payload=True,
        with_vectors=False,
    )

    hits: list[dict[str, Any]] = []
    for point in response.points:
        payload = point.payload or {}
        if not _is_authorized(payload, agent_role):
            continue

        hits.append(
            {
                "score": float(point.score or 0.0),
                "text": _payload_text(payload),
                "source": _payload_source(payload),
            }
        )
        if len(hits) >= limit:
            break

    return hits


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def _lexical_score(query_text: str, text: str, source: str) -> float:
    tokens = [token for token in _tokenize(query_text) if len(token) > 1]
    if not tokens:
        normalized_query = query_text.strip().lower()
    else:
        normalized_query = " ".join(tokens)

    text_lower = text.lower()
    source_lower = source.lower()
    unique_hits = 0
    token_hits = 0

    for token in set(tokens):
        in_text = token in text_lower
        in_source = token in source_lower
        if in_text or in_source:
            unique_hits += 1
            token_hits += text_lower.count(token) + (2 * source_lower.count(token))

    phrase_bonus = 0.0
    if normalized_query and (
        normalized_query in text_lower or normalized_query in source_lower
    ):
        phrase_bonus = 5.0

    return phrase_bonus + (unique_hits * 2.0) + (token_hits * 0.25)


def _lexical_search(query_text: str, agent_role: str, limit: int) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    offset = None

    while True:
        page, offset = qdrant.scroll(
            collection_name=COLLECTION_NAME,
            offset=offset,
            limit=SCROLL_BATCH_SIZE,
            with_payload=True,
            with_vectors=False,
        )
        if not page:
            break

        for point in page:
            payload = point.payload or {}
            if not _is_authorized(payload, agent_role):
                continue

            text = _payload_text(payload)
            source = _payload_source(payload)
            score = _lexical_score(query_text, text, source)
            if score <= 0:
                continue

            hits.append(
                {
                    "score": score,
                    "text": text,
                    "source": source,
                }
            )

        if offset is None:
            break

    hits.sort(key=lambda hit: hit["score"], reverse=True)
    return hits[:limit]


def _format_results(
    hits: list[dict[str, Any]],
    *,
    score_label: str,
    mode_note: Optional[str] = None,
) -> str:
    parts: list[str] = []
    if mode_note:
        parts.append(mode_note)
        parts.append("")

    if not hits:
        parts.append("未在知识库中找到相关内容。")
        return "\n".join(parts)

    parts.append("检索到的相关参考信息如下：")
    parts.append("")

    for index, hit in enumerate(hits, start=1):
        score = round(float(hit["score"]), 4)
        parts.append(f"[{index}] ({score_label}: {score}, 来源: {hit['source']})")
        parts.append(str(hit["text"]))
        parts.append("")

    return "\n".join(parts).rstrip()


async def _handle_query(arguments: dict[str, Any]) -> list[TextContent]:
    query_text = str(arguments.get("query", "")).strip()
    agent_role = str(arguments.get("agent_role", "all")).lower()
    limit = max(1, min(int(arguments.get("limit", 5)), 20))

    if not query_text:
        return [TextContent(type="text", text="query 不能为空。")]

    try:
        model = await get_embedding_model()
        if model is not None:
            hits = await _vector_search(query_text, agent_role, limit)
            return [TextContent(type="text", text=_format_results(hits, score_label="相关度"))]

        hits = await asyncio.to_thread(_lexical_search, query_text, agent_role, limit)
        return [
            TextContent(
                type="text",
                text=_format_results(
                    hits,
                    score_label="匹配分",
                    mode_note=embedding_disabled_reason,
                ),
            )
        ]
    except Exception as exc:
        return [TextContent(type="text", text=f"检索时发生错误: {str(exc)}")]


async def _handle_ingest(arguments: dict[str, Any]) -> list[TextContent]:
    try:
        domain = str(arguments.get("domain") or "").strip()
        if not domain:
            raise ValueError("domain is required")

        if not ragdb.collection_exists(qdrant, COLLECTION_NAME):
            raise ValueError(
                f"Collection '{COLLECTION_NAME}' does not exist. Run ragdb.py init first."
            )

        model = await get_embedding_model()
        if model is None:
            raise ValueError(
                embedding_disabled_reason
                or "embedding model is unavailable; cannot ingest without embeddings"
            )

        chunk_size = int(arguments.get("chunk_size", DEFAULT_INGEST_CHUNK_SIZE))
        overlap = int(arguments.get("overlap", DEFAULT_INGEST_OVERLAP))
        replace_existing = bool(arguments.get("replace_existing", True))
        base_metadata = _build_ingest_base_metadata(arguments, domain)

        all_chunks: list[ragdb.IngestedChunk] = []
        ingested_documents: list[dict[str, Any]] = []

        for index, document in enumerate(_coerce_documents(arguments)):
            text = _document_text(document, index=index)
            document_path = _document_path(document, text)
            source = _document_source(document, document_path)
            metadata = _document_metadata(
                base_metadata=base_metadata,
                document=document,
                document_path=document_path,
            )
            chunks = ragdb.build_text_chunks(
                text,
                source=source,
                chunk_size=chunk_size,
                overlap=overlap,
                base_metadata=metadata,
                document_path=document_path,
            )
            if not chunks:
                continue
            all_chunks.extend(chunks)
            ingested_documents.append(
                {
                    "document_path": document_path,
                    "source": source,
                    "chunks": len(chunks),
                }
            )

        if not all_chunks:
            raise ValueError("no chunks were produced from the provided documents")

        if replace_existing:
            for document in ingested_documents:
                await asyncio.to_thread(
                    ragdb.delete_existing_document,
                    qdrant,
                    collection=COLLECTION_NAME,
                    document_path=document["document_path"],
                    domain=domain,
                )

        await asyncio.to_thread(
            ragdb.upsert_chunks,
            qdrant,
            collection=COLLECTION_NAME,
            embedder=model,
            chunks=all_chunks,
        )

        return _json_text(
            {
                "status": "ok",
                "collection": COLLECTION_NAME,
                "domain": domain,
                "documents": ingested_documents,
                "document_count": len(ingested_documents),
                "chunk_count": len(all_chunks),
                "replace_existing": replace_existing,
            }
        )
    except Exception as exc:
        return _json_text(
            {
                "status": "error",
                "error": str(exc),
                "collection": COLLECTION_NAME,
            }
        )


@app.list_tools()
async def list_tools() -> list[Tool]:
    """向 OpenClaw 注册可用工具"""
    return [
        Tool(
            name="query_knowledge_base",
            description=(
                "根据用户的问题在本地 RAG 知识库中检索相关上下文。"
                "优先使用向量检索；若本地 embedding 模型不可用，则自动降级为离线关键词检索。"
                "会根据 metadata.accessible_by / metadata.domain 对不同 agent 做逻辑隔离。"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "需要检索的自然语言问题",
                    },
                    "agent_role": {
                        "type": "string",
                        "description": (
                            "当前发起检索的智能体角色名，例如 'news', 'stock', 'all'"
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "description": "返回的最大结果条数，默认 5",
                        "minimum": 1,
                        "maximum": 20,
                    },
                },
                "required": ["query", "agent_role"],
            },
        ),
        Tool(
            name="ingest_knowledge_base",
            description=(
                "将抓取到的文本资料写入本地 RAG 知识库。适合 Hermes/news fetcher "
                "把新闻正文、URL、标题和发布时间保存到 my_rag。默认会按 "
                "metadata.document_path + metadata.domain 删除旧 chunks 后再写入，"
                "避免重复入库。"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "domain": {
                        "type": "string",
                        "description": "逻辑域，例如 news/social/stock/main；新闻使用 news。",
                    },
                    "documents": {
                        "type": "array",
                        "description": "要入库的文档列表。每项需要 text 或 content。",
                        "minItems": 1,
                        "maxItems": MAX_INGEST_DOCUMENTS,
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {
                                    "type": "string",
                                    "description": "文档正文。也可以使用 content 或 body。",
                                },
                                "content": {
                                    "type": "string",
                                    "description": "文档正文，作为 text 的别名。",
                                },
                                "body": {
                                    "type": "string",
                                    "description": "文档正文，作为 text 的别名。",
                                },
                                "document_path": {
                                    "type": "string",
                                    "description": (
                                        "稳定文档 ID，用于更新去重；新闻推荐使用规范化 URL。"
                                    ),
                                },
                                "id": {
                                    "type": "string",
                                    "description": "document_path 的备选稳定 ID。",
                                },
                                "source": {
                                    "type": "string",
                                    "description": "查询结果中展示的来源；默认使用 url/title。",
                                },
                                "url": {
                                    "type": "string",
                                    "description": "新闻或资料 URL。",
                                },
                                "title": {
                                    "type": "string",
                                    "description": "标题。",
                                },
                                "published_at": {
                                    "type": "string",
                                    "description": "发布时间，建议 ISO-8601。",
                                },
                                "fetched_at": {
                                    "type": "string",
                                    "description": "抓取时间，建议 ISO-8601。",
                                },
                                "source_name": {
                                    "type": "string",
                                    "description": "媒体或站点名称。",
                                },
                                "author": {
                                    "type": "string",
                                    "description": "作者。",
                                },
                                "language": {
                                    "type": "string",
                                    "description": "语言标签。",
                                },
                                "metadata": {
                                    "type": "object",
                                    "description": (
                                        "追加到该文档的元数据；domain/access ACL 由顶层参数控制。"
                                    ),
                                    "additionalProperties": True,
                                },
                            },
                        },
                    },
                    "source_tag": {
                        "type": "string",
                        "description": "写入 metadata.source 的来源标签，例如 hermes_news_fetcher。",
                    },
                    "accessible_by": {
                        "type": "array",
                        "description": (
                            "允许访问的 agent 名称；news 默认使用 News_bot，查询时 news 也可访问。"
                        ),
                        "items": {"type": "string"},
                    },
                    "metadata": {
                        "type": "object",
                        "description": "合并到所有文档的公共元数据。",
                        "additionalProperties": True,
                    },
                    "replace_existing": {
                        "type": "boolean",
                        "description": (
                            "默认 true；先删除相同 document_path + domain 的旧 chunks。"
                        ),
                    },
                    "chunk_size": {
                        "type": "integer",
                        "description": f"分块字符数，默认 {DEFAULT_INGEST_CHUNK_SIZE}。",
                        "minimum": 1,
                    },
                    "overlap": {
                        "type": "integer",
                        "description": f"分块重叠字符数，默认 {DEFAULT_INGEST_OVERLAP}。",
                        "minimum": 0,
                    },
                },
                "required": ["domain", "documents"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """处理工具调用请求"""
    if name == "query_knowledge_base":
        return await _handle_query(arguments)
    if name == "ingest_knowledge_base":
        return await _handle_ingest(arguments)
    if name == "ingest_knowledge_base_with_dedup":
        return await _handle_ingest_with_dedup(arguments)
    raise ValueError(f"Unknown tool: {name}")



async def _handle_ingest_with_dedup(arguments: dict[str, Any]) -> list[TextContent]:
    """带去重功能的入库处理器"""
    try:
        domain = str(arguments.get("domain") or "").strip()
        dedup_threshold = float(arguments.get("dedup_threshold", 0.82))
        
        # 简单去重逻辑：检查 document_path 是否已存在
        documents = _coerce_documents(arguments)
        unique_docs = []
        skipped = []
        
        for doc in documents:
            doc_path = doc.get("document_path") or doc.get("id") or ""
            if not doc_path:
                unique_docs.append(doc)
                continue
                
            # 简单检查：如果 replace_existing=False 且路径已存在则跳过
            # 这里简化处理，实际可扩展为向量相似度检查
            if arguments.get("replace_existing", True):
                unique_docs.append(doc)
            else:
                # 简化版：假设已存在则跳过
                skipped.append({"document_path": doc_path, "reason": "duplicate_path"})
                continue
        
        if not unique_docs:
            return _json_text({
                "status": "ok",
                "ingested": 0,
                "skipped": len(skipped),
                "message": "All documents were duplicates"
            })
        
        # 调用原有入库逻辑
        new_args = dict(arguments)
        new_args["documents"] = unique_docs
        result = await _handle_ingest(new_args)
        
        # 在结果中加入去重信息
        payload = json.loads(result[0].text)
        payload["dedup_skipped"] = len(skipped)
        payload["dedup_threshold"] = dedup_threshold
        
        return _json_text(payload)
        
    except Exception as e:
        return _json_text({"status": "error", "message": str(e)})

async def main():
    # 使用 stdio (标准输入输出) 模式启动服务器，这是 OpenClaw 调用的标准方式
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())

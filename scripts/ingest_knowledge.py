import argparse
from pathlib import Path
import time
from langchain_core.documents import Document
from pymilvus import DataType, MilvusClient
from app.config import settings
from app.rag.retriever import rag_retriever
from app.rag.splitter import split_knowledge_file

PROJECT_DIR = Path(__file__).resolve().parents[1]


def load_and_split(file_path: Path) -> list[Document]:
    if not file_path.exists():
        raise FileNotFoundError(f"知识库文件不存在: {file_path}")
    return [doc for doc in split_knowledge_file(str(file_path)) if doc.page_content.strip()]


def create_physical_collection(client: MilvusClient, collection_name: str, dim: int) -> None:
    if client.has_collection(collection_name):
        client.drop_collection(collection_name)

    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dim)
    schema.add_field(field_name="chunk_id", datatype=DataType.VARCHAR, max_length=64)
    schema.add_field(field_name="type", datatype=DataType.VARCHAR, max_length=64)
    schema.add_field(field_name="section", datatype=DataType.VARCHAR, max_length=128)
    schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=256)
    schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=256)
    schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=4096)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )

    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        index_params=index_params,
    )


def switch_alias_atomically(
    client: MilvusClient, alias_name: str, new_physical_name: str
) -> None:
    old_physical_name: str | None = None
    is_existing_alias = False

    try:
        alias_info = client.describe_alias(alias_name)
        if isinstance(alias_info, dict) and alias_info.get("collection_name"):
            old_physical_name = alias_info["collection_name"]
            is_existing_alias = True
    except Exception:
        is_existing_alias = False

    if is_existing_alias:
        client.alter_alias(collection_name=new_physical_name, alias=alias_name)
        if (
            old_physical_name
            and old_physical_name != new_physical_name
            and old_physical_name in client.list_collections()
        ):
            client.drop_collection(old_physical_name)
    else:
        # 若此前存在同名的非别名物理集合，先清理再绑定别名
        if alias_name in client.list_collections():
            client.drop_collection(alias_name)
        client.create_alias(collection_name=new_physical_name, alias=alias_name)


def ingest(file_path: Path) -> None:
    docs = load_and_split(file_path)
    if not docs:
        raise ValueError(f"知识库文件为空或解析失败：{file_path}")

    texts = [doc.page_content.strip() for doc in docs]
    print(f"结构化切分完成，共 {len(docs)} 个分块，正在获取向量...")
    vectors = rag_retriever.embed_documents(texts)
    dim = len(vectors[0])
    print(f"向量生成完成 | 维度: {dim} | 缓存统计: {rag_retriever.cache.stats()}")

    client = rag_retriever.client
    alias_name = settings.milvus_collection_name
    physical_name = f"{alias_name}_{int(time.time())}"

    create_physical_collection(client, physical_name, dim=dim)

    rows = [
        {
            "id": idx + 1,
            "vector": vec,
            "chunk_id": f"chunk_{idx + 1:04d}",
            "type": str(doc.metadata.get("type", "rule")),
            "section": str(doc.metadata.get("section", ""))[:120],
            "title": str(doc.metadata.get("title", ""))[:240],
            "source": str(doc.metadata.get("source", file_path.name))[:240],
            "text": doc.page_content.strip()[:4000],
        }
        for idx, (doc, vec) in enumerate(zip(docs, vectors))
    ]

    client.insert(collection_name=physical_name, data=rows)
    client.flush(physical_name)
    client.load_collection(physical_name)

    switch_alias_atomically(client, alias_name=alias_name, new_physical_name=physical_name)

    stats = client.get_collection_stats(alias_name)
    print(
        f"热更新入库完成 | 数据库: {settings.milvus_db_name} | "
        f"别名: {alias_name} -> 物理集合: {physical_name} | 统计: {stats}"
    )


if __name__ == "__main__":
    default_file = Path(settings.knowledge_file)
    if not default_file.is_absolute():
        default_file = PROJECT_DIR / default_file

    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, default=default_file)
    args = parser.parse_args()

    target_file = args.file
    if not target_file.is_absolute():
        target_file = PROJECT_DIR / target_file

    ingest(target_file)
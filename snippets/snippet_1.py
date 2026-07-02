from llama_index.core import VectorStoreIndex, MetadataFilters

filters = MetadataFilters(filters=[
    ("jurisdiction", "EU"),
    ("clause_type", "liability"),
    ("effective_date", ">=", "2022-01-01"),
])
retriever = index.as_retriever(
    similarity_top_k=10,
    filters=filters,
    hybrid=True,  # BM25 + dense
)
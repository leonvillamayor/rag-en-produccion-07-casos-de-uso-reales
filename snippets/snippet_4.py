# Pseudocódigo del paso de reformat
def render_snippet(chunk: CodeChunk) -> str:
    return (
        f"```{chunk.language}\n"
        f"{chunk.content}\n```\n"
        f"— `{chunk.path}:L{chunk.start_line}-L{chunk.end_line}`"
    )
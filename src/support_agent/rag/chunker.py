import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

_HEADER_LINE_RE = re.compile(r"^([a-z_]+):\s*(.+)$")


@dataclass(frozen=True)
class PolicyChunk:
    doc_id: str
    source_file: str
    doc_title: str
    section_title: str
    content: str
    content_hash: str

    @property
    def embedding_text(self) -> str:
        """Rich text embedded into sqlite-vec so section context is preserved."""
        return f"{self.doc_title} — {self.section_title}\n{self.content}"


def parse_policy_file(path: Path) -> list[PolicyChunk]:
    """Parse one Markdown policy file into heading-scoped chunks."""
    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
    lines = raw.splitlines()

    metadata: dict[str, str] = {}
    body_start = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            body_start = idx + 1
            break
        match = _HEADER_LINE_RE.match(stripped)
        if match:
            metadata[match.group(1)] = match.group(2).strip()
        else:
            body_start = idx
            break

    doc_id = metadata.get("doc_id") or path.stem.split("_", 1)[0]
    doc_title = metadata.get("title") or path.stem

    chunks: list[PolicyChunk] = []
    current_section: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if current_section is None:
            return
        text = " ".join(line.strip() for line in buffer if line.strip())
        if not text:
            return
        digest = hashlib.sha256(f"{doc_id}|{current_section}|{text}".encode()).hexdigest()
        chunks.append(
            PolicyChunk(
                doc_id=doc_id,
                source_file=path.name,
                doc_title=doc_title,
                section_title=current_section,
                content=text,
                content_hash=digest,
            )
        )

    for line in lines[body_start:]:
        stripped = line.strip()
        if stripped.startswith("# ") and "title" not in metadata:
            doc_title = stripped[2:].strip()
        elif stripped.startswith("## "):
            flush()
            current_section = stripped[3:].strip()
            buffer = []
        elif current_section is not None:
            buffer.append(stripped)

    flush()
    return chunks


def load_policy_chunks(policies_dir: Path) -> list[PolicyChunk]:
    """Load and chunk every Markdown file in policies_dir in deterministic order."""
    chunks: list[PolicyChunk] = []
    for path in sorted(policies_dir.glob("*.md")):
        chunks.extend(parse_policy_file(path))
    return chunks
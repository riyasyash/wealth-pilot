from pydantic import BaseModel, ConfigDict, Field, field_validator


class FinancialDocumentQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2_000)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query cannot be empty")
        return value


class DocumentCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    source_id: str
    document_id: str
    document_title: str
    chunk_index: int
    source_path: str
    page_number: int | None = None


class FinancialDocumentAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    abstained: bool
    citations: list[DocumentCitation]
// Generated from the Trail backend OpenAPI schema
// (app.openapi()["components"]["schemas"]). Do not edit by hand;
// see src/api/contract.test.ts for how to regenerate it.
export const backendSchemas = {
  "AddPaperRequest": {
    "properties": {
      "external_id": {
        "type": "string",
        "minLength": 1,
        "title": "External Id"
      },
      "force": {
        "type": "boolean",
        "title": "Force",
        "default": false
      }
    },
    "type": "object",
    "required": [
      "external_id"
    ],
    "title": "AddPaperRequest"
  },
  "AddPaperResponse": {
    "properties": {
      "paper_id": {
        "type": "string",
        "format": "uuid",
        "title": "Paper Id"
      },
      "status": {
        "type": "string",
        "enum": [
          "queued",
          "processing",
          "ready",
          "failed"
        ],
        "title": "Status"
      },
      "job_id": {
        "anyOf": [
          {
            "type": "string",
            "format": "uuid"
          },
          {
            "type": "null"
          }
        ],
        "title": "Job Id"
      },
      "document_id": {
        "anyOf": [
          {
            "type": "string",
            "format": "uuid"
          },
          {
            "type": "null"
          }
        ],
        "title": "Document Id"
      },
      "chunk_count": {
        "type": "integer",
        "title": "Chunk Count",
        "default": 0
      },
      "references_count": {
        "type": "integer",
        "title": "References Count",
        "default": 0
      },
      "processing_time_ms": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Processing Time Ms"
      },
      "error": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Error"
      },
      "reused": {
        "anyOf": [
          {
            "type": "boolean"
          },
          {
            "type": "null"
          }
        ],
        "title": "Reused"
      }
    },
    "type": "object",
    "required": [
      "paper_id",
      "status"
    ],
    "title": "AddPaperResponse"
  },
  "AskCitation": {
    "properties": {
      "chunk_id": {
        "type": "string",
        "format": "uuid",
        "title": "Chunk Id"
      },
      "paper_id": {
        "type": "string",
        "format": "uuid",
        "title": "Paper Id"
      },
      "title": {
        "type": "string",
        "title": "Title"
      },
      "section_path": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Section Path"
      },
      "page_start": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Page Start"
      },
      "page_end": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Page End"
      },
      "char_start": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Char Start"
      },
      "char_end": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Char End"
      },
      "quote": {
        "type": "string",
        "title": "Quote"
      },
      "support_status": {
        "type": "string",
        "enum": [
          "verified",
          "unsupported"
        ],
        "title": "Support Status"
      }
    },
    "type": "object",
    "required": [
      "chunk_id",
      "paper_id",
      "title",
      "quote",
      "support_status"
    ],
    "title": "AskCitation"
  },
  "AskRequest": {
    "properties": {
      "paper_id": {
        "type": "string",
        "format": "uuid",
        "title": "Paper Id"
      },
      "question": {
        "type": "string",
        "minLength": 1,
        "title": "Question"
      }
    },
    "type": "object",
    "required": [
      "paper_id",
      "question"
    ],
    "title": "AskRequest"
  },
  "AskResponse": {
    "properties": {
      "answer_id": {
        "type": "string",
        "format": "uuid",
        "title": "Answer Id"
      },
      "answer": {
        "type": "string",
        "title": "Answer"
      },
      "insufficient_evidence": {
        "type": "boolean",
        "title": "Insufficient Evidence"
      },
      "verification_status": {
        "type": "string",
        "enum": [
          "verified",
          "partial",
          "insufficient",
          "failed"
        ],
        "title": "Verification Status"
      },
      "paper_id": {
        "type": "string",
        "format": "uuid",
        "title": "Paper Id"
      },
      "title": {
        "type": "string",
        "title": "Title"
      },
      "citations": {
        "items": {
          "$ref": "#/components/schemas/AskCitation"
        },
        "type": "array",
        "title": "Citations"
      },
      "warnings": {
        "items": {
          "type": "string"
        },
        "type": "array",
        "title": "Warnings",
        "default": []
      },
      "provider": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Provider"
      },
      "model": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Model"
      },
      "prompt_version": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Prompt Version"
      },
      "embedding_model": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Embedding Model"
      },
      "index_version": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Index Version"
      },
      "chunking_version": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Chunking Version"
      },
      "latency_ms": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Latency Ms"
      }
    },
    "type": "object",
    "required": [
      "answer_id",
      "answer",
      "insufficient_evidence",
      "verification_status",
      "paper_id",
      "title",
      "citations"
    ],
    "title": "AskResponse"
  },
  "DiscoveryPaperOut": {
    "properties": {
      "external_id": {
        "type": "string",
        "title": "External Id"
      },
      "title": {
        "type": "string",
        "title": "Title"
      },
      "authors": {
        "items": {
          "type": "string"
        },
        "type": "array",
        "title": "Authors",
        "default": []
      },
      "published": {
        "anyOf": [
          {
            "type": "string",
            "format": "date"
          },
          {
            "type": "null"
          }
        ],
        "title": "Published"
      },
      "abstract": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Abstract"
      },
      "url": {
        "type": "string",
        "title": "Url"
      },
      "pdf_url": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Pdf Url"
      },
      "source": {
        "type": "string",
        "title": "Source",
        "default": "arxiv"
      }
    },
    "type": "object",
    "required": [
      "external_id",
      "title",
      "url"
    ],
    "title": "DiscoveryPaperOut"
  },
  "DiscoveryResponse": {
    "properties": {
      "items": {
        "items": {
          "$ref": "#/components/schemas/DiscoveryPaperOut"
        },
        "type": "array",
        "title": "Items"
      }
    },
    "type": "object",
    "required": [
      "items"
    ],
    "title": "DiscoveryResponse"
  },
  "DocumentInfo": {
    "properties": {
      "document_id": {
        "type": "string",
        "format": "uuid",
        "title": "Document Id"
      },
      "status": {
        "type": "string",
        "title": "Status"
      },
      "page_count": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Page Count"
      },
      "content_hash": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Content Hash"
      },
      "parser_name": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Parser Name"
      },
      "parser_version": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Parser Version"
      },
      "warnings": {
        "items": {
          "type": "string"
        },
        "type": "array",
        "title": "Warnings",
        "default": []
      },
      "extracted_at": {
        "anyOf": [
          {
            "type": "string",
            "format": "date-time"
          },
          {
            "type": "null"
          }
        ],
        "title": "Extracted At"
      },
      "error": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Error"
      }
    },
    "type": "object",
    "required": [
      "document_id",
      "status"
    ],
    "title": "DocumentInfo"
  },
  "ErrorDetail": {
    "properties": {
      "code": {
        "type": "string",
        "title": "Code"
      },
      "message": {
        "type": "string",
        "title": "Message"
      },
      "details": {
        "additionalProperties": true,
        "type": "object",
        "title": "Details",
        "default": {}
      }
    },
    "type": "object",
    "required": [
      "code",
      "message"
    ],
    "title": "ErrorDetail"
  },
  "ErrorResponse": {
    "properties": {
      "error": {
        "$ref": "#/components/schemas/ErrorDetail"
      }
    },
    "type": "object",
    "required": [
      "error"
    ],
    "title": "ErrorResponse"
  },
  "HTTPValidationError": {
    "properties": {
      "detail": {
        "items": {
          "$ref": "#/components/schemas/ValidationError"
        },
        "type": "array",
        "title": "Detail"
      }
    },
    "type": "object",
    "title": "HTTPValidationError"
  },
  "HealthResponse": {
    "properties": {
      "status": {
        "type": "string",
        "title": "Status",
        "default": "ok"
      },
      "services": {
        "additionalProperties": {
          "type": "string"
        },
        "type": "object",
        "title": "Services",
        "default": {}
      }
    },
    "type": "object",
    "title": "HealthResponse"
  },
  "IngestionJobInfo": {
    "properties": {
      "job_id": {
        "type": "string",
        "format": "uuid",
        "title": "Job Id"
      },
      "paper_id": {
        "type": "string",
        "format": "uuid",
        "title": "Paper Id"
      },
      "status": {
        "type": "string",
        "enum": [
          "queued",
          "running",
          "succeeded",
          "failed",
          "cancelled"
        ],
        "title": "Status"
      },
      "attempts": {
        "type": "integer",
        "title": "Attempts",
        "default": 0
      },
      "max_attempts": {
        "type": "integer",
        "title": "Max Attempts",
        "default": 3
      },
      "force": {
        "type": "boolean",
        "title": "Force",
        "default": false
      },
      "enqueued_at": {
        "anyOf": [
          {
            "type": "string",
            "format": "date-time"
          },
          {
            "type": "null"
          }
        ],
        "title": "Enqueued At"
      },
      "started_at": {
        "anyOf": [
          {
            "type": "string",
            "format": "date-time"
          },
          {
            "type": "null"
          }
        ],
        "title": "Started At"
      },
      "finished_at": {
        "anyOf": [
          {
            "type": "string",
            "format": "date-time"
          },
          {
            "type": "null"
          }
        ],
        "title": "Finished At"
      },
      "run_after": {
        "anyOf": [
          {
            "type": "string",
            "format": "date-time"
          },
          {
            "type": "null"
          }
        ],
        "title": "Run After"
      },
      "last_error_code": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Last Error Code"
      },
      "last_error": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Last Error"
      },
      "processing_time_ms": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Processing Time Ms"
      }
    },
    "type": "object",
    "required": [
      "job_id",
      "paper_id",
      "status"
    ],
    "title": "IngestionJobInfo",
    "description": "Latest ingestion job for a paper (also the job-status response)."
  },
  "PaperDetail": {
    "properties": {
      "paper_id": {
        "type": "string",
        "format": "uuid",
        "title": "Paper Id"
      },
      "external_id": {
        "type": "string",
        "title": "External Id"
      },
      "source": {
        "type": "string",
        "title": "Source"
      },
      "title": {
        "type": "string",
        "title": "Title"
      },
      "abstract": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Abstract"
      },
      "authors": {
        "items": {},
        "type": "array",
        "title": "Authors",
        "default": []
      },
      "published_at": {
        "anyOf": [
          {
            "type": "string",
            "format": "date"
          },
          {
            "type": "null"
          }
        ],
        "title": "Published At"
      },
      "year": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Year"
      },
      "venue": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Venue"
      },
      "doi": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Doi"
      },
      "pdf_url": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Pdf Url"
      },
      "status": {
        "type": "string",
        "enum": [
          "queued",
          "processing",
          "ready",
          "failed"
        ],
        "title": "Status"
      },
      "error": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Error"
      },
      "index_version": {
        "type": "string",
        "title": "Index Version"
      },
      "processing_started_at": {
        "anyOf": [
          {
            "type": "string",
            "format": "date-time"
          },
          {
            "type": "null"
          }
        ],
        "title": "Processing Started At"
      },
      "added_at": {
        "anyOf": [
          {
            "type": "string",
            "format": "date-time"
          },
          {
            "type": "null"
          }
        ],
        "title": "Added At"
      },
      "updated_at": {
        "anyOf": [
          {
            "type": "string",
            "format": "date-time"
          },
          {
            "type": "null"
          }
        ],
        "title": "Updated At"
      },
      "document": {
        "anyOf": [
          {
            "$ref": "#/components/schemas/DocumentInfo"
          },
          {
            "type": "null"
          }
        ]
      },
      "chunk_count": {
        "type": "integer",
        "title": "Chunk Count",
        "default": 0
      },
      "references": {
        "items": {},
        "type": "array",
        "title": "References",
        "default": []
      },
      "job": {
        "anyOf": [
          {
            "$ref": "#/components/schemas/IngestionJobInfo"
          },
          {
            "type": "null"
          }
        ]
      }
    },
    "type": "object",
    "required": [
      "paper_id",
      "external_id",
      "source",
      "title",
      "status",
      "index_version"
    ],
    "title": "PaperDetail"
  },
  "PaperListResponse": {
    "properties": {
      "items": {
        "items": {
          "$ref": "#/components/schemas/PaperSummary"
        },
        "type": "array",
        "title": "Items"
      }
    },
    "type": "object",
    "required": [
      "items"
    ],
    "title": "PaperListResponse"
  },
  "PaperSummary": {
    "properties": {
      "paper_id": {
        "type": "string",
        "format": "uuid",
        "title": "Paper Id"
      },
      "title": {
        "type": "string",
        "title": "Title"
      },
      "status": {
        "type": "string",
        "enum": [
          "queued",
          "processing",
          "ready",
          "failed"
        ],
        "title": "Status"
      },
      "chunk_count": {
        "type": "integer",
        "title": "Chunk Count",
        "default": 0
      },
      "references_count": {
        "type": "integer",
        "title": "References Count",
        "default": 0
      },
      "added_at": {
        "anyOf": [
          {
            "type": "string",
            "format": "date-time"
          },
          {
            "type": "null"
          }
        ],
        "title": "Added At"
      }
    },
    "type": "object",
    "required": [
      "paper_id",
      "title",
      "status"
    ],
    "title": "PaperSummary"
  },
  "SearchRequest": {
    "properties": {
      "paper_id": {
        "type": "string",
        "format": "uuid",
        "title": "Paper Id"
      },
      "query": {
        "type": "string",
        "minLength": 1,
        "title": "Query"
      },
      "limit": {
        "type": "integer",
        "maximum": 50.0,
        "minimum": 1.0,
        "title": "Limit",
        "default": 10
      }
    },
    "type": "object",
    "required": [
      "paper_id",
      "query"
    ],
    "title": "SearchRequest"
  },
  "SearchResponse": {
    "properties": {
      "query": {
        "type": "string",
        "title": "Query"
      },
      "results": {
        "items": {
          "$ref": "#/components/schemas/SearchResult"
        },
        "type": "array",
        "title": "Results"
      }
    },
    "type": "object",
    "required": [
      "query",
      "results"
    ],
    "title": "SearchResponse"
  },
  "SearchResult": {
    "properties": {
      "chunk_id": {
        "type": "string",
        "format": "uuid",
        "title": "Chunk Id"
      },
      "paper_id": {
        "type": "string",
        "format": "uuid",
        "title": "Paper Id"
      },
      "title": {
        "type": "string",
        "title": "Title"
      },
      "score": {
        "type": "number",
        "title": "Score"
      },
      "text": {
        "type": "string",
        "title": "Text"
      },
      "section_path": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Section Path"
      },
      "page_start": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Page Start"
      },
      "page_end": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Page End"
      },
      "char_start": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Char Start"
      },
      "char_end": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Char End"
      }
    },
    "type": "object",
    "required": [
      "chunk_id",
      "paper_id",
      "title",
      "score",
      "text"
    ],
    "title": "SearchResult"
  },
  "ValidationError": {
    "properties": {
      "loc": {
        "items": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "integer"
            }
          ]
        },
        "type": "array",
        "title": "Location"
      },
      "msg": {
        "type": "string",
        "title": "Message"
      },
      "type": {
        "type": "string",
        "title": "Error Type"
      },
      "input": {
        "title": "Input"
      },
      "ctx": {
        "type": "object",
        "title": "Context"
      }
    },
    "type": "object",
    "required": [
      "loc",
      "msg",
      "type"
    ],
    "title": "ValidationError"
  }
} as const

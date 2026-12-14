// Generated from the Trail backend OpenAPI schema
// (app.openapi()["components"]["schemas"]). Do not edit by hand;
// see src/api/contract.test.ts for how to regenerate it.
export const backendSchemas = {
  "AddPaperRequest": {
    "properties": {
      "external_id": {
        "minLength": 1,
        "title": "External Id",
        "type": "string"
      }
    },
    "required": [
      "external_id"
    ],
    "title": "AddPaperRequest",
    "type": "object"
  },
  "AddPaperResponse": {
    "properties": {
      "chunk_count": {
        "default": 0,
        "title": "Chunk Count",
        "type": "integer"
      },
      "document_id": {
        "anyOf": [
          {
            "format": "uuid",
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Document Id"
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
      "paper_id": {
        "format": "uuid",
        "title": "Paper Id",
        "type": "string"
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
      "references_count": {
        "default": 0,
        "title": "References Count",
        "type": "integer"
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
      },
      "status": {
        "enum": [
          "ready",
          "failed"
        ],
        "title": "Status",
        "type": "string"
      }
    },
    "required": [
      "paper_id",
      "status"
    ],
    "title": "AddPaperResponse",
    "type": "object"
  },
  "AskCitation": {
    "properties": {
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
      "chunk_id": {
        "format": "uuid",
        "title": "Chunk Id",
        "type": "string"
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
      "paper_id": {
        "format": "uuid",
        "title": "Paper Id",
        "type": "string"
      },
      "quote": {
        "title": "Quote",
        "type": "string"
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
      "support_status": {
        "enum": [
          "verified",
          "unsupported"
        ],
        "title": "Support Status",
        "type": "string"
      },
      "title": {
        "title": "Title",
        "type": "string"
      }
    },
    "required": [
      "chunk_id",
      "paper_id",
      "title",
      "quote",
      "support_status"
    ],
    "title": "AskCitation",
    "type": "object"
  },
  "AskRequest": {
    "properties": {
      "paper_id": {
        "format": "uuid",
        "title": "Paper Id",
        "type": "string"
      },
      "question": {
        "minLength": 1,
        "title": "Question",
        "type": "string"
      }
    },
    "required": [
      "paper_id",
      "question"
    ],
    "title": "AskRequest",
    "type": "object"
  },
  "AskResponse": {
    "properties": {
      "answer": {
        "title": "Answer",
        "type": "string"
      },
      "answer_id": {
        "format": "uuid",
        "title": "Answer Id",
        "type": "string"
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
      "citations": {
        "items": {
          "$ref": "#/components/schemas/AskCitation"
        },
        "title": "Citations",
        "type": "array"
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
      "insufficient_evidence": {
        "title": "Insufficient Evidence",
        "type": "boolean"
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
      "paper_id": {
        "format": "uuid",
        "title": "Paper Id",
        "type": "string"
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
      "title": {
        "title": "Title",
        "type": "string"
      },
      "verification_status": {
        "enum": [
          "verified",
          "partial",
          "insufficient",
          "failed"
        ],
        "title": "Verification Status",
        "type": "string"
      },
      "warnings": {
        "default": [],
        "items": {
          "type": "string"
        },
        "title": "Warnings",
        "type": "array"
      }
    },
    "required": [
      "answer_id",
      "answer",
      "insufficient_evidence",
      "verification_status",
      "paper_id",
      "title",
      "citations"
    ],
    "title": "AskResponse",
    "type": "object"
  },
  "DiscoveryPaperOut": {
    "properties": {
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
        "default": [],
        "items": {
          "type": "string"
        },
        "title": "Authors",
        "type": "array"
      },
      "external_id": {
        "title": "External Id",
        "type": "string"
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
      "published": {
        "anyOf": [
          {
            "format": "date",
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Published"
      },
      "source": {
        "default": "arxiv",
        "title": "Source",
        "type": "string"
      },
      "title": {
        "title": "Title",
        "type": "string"
      },
      "url": {
        "title": "Url",
        "type": "string"
      }
    },
    "required": [
      "external_id",
      "title",
      "url"
    ],
    "title": "DiscoveryPaperOut",
    "type": "object"
  },
  "DiscoveryResponse": {
    "properties": {
      "items": {
        "items": {
          "$ref": "#/components/schemas/DiscoveryPaperOut"
        },
        "title": "Items",
        "type": "array"
      }
    },
    "required": [
      "items"
    ],
    "title": "DiscoveryResponse",
    "type": "object"
  },
  "DocumentInfo": {
    "properties": {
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
      "document_id": {
        "format": "uuid",
        "title": "Document Id",
        "type": "string"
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
      "extracted_at": {
        "anyOf": [
          {
            "format": "date-time",
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Extracted At"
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
      "status": {
        "title": "Status",
        "type": "string"
      },
      "warnings": {
        "default": [],
        "items": {
          "type": "string"
        },
        "title": "Warnings",
        "type": "array"
      }
    },
    "required": [
      "document_id",
      "status"
    ],
    "title": "DocumentInfo",
    "type": "object"
  },
  "ErrorDetail": {
    "properties": {
      "code": {
        "title": "Code",
        "type": "string"
      },
      "details": {
        "additionalProperties": true,
        "default": {},
        "title": "Details",
        "type": "object"
      },
      "message": {
        "title": "Message",
        "type": "string"
      }
    },
    "required": [
      "code",
      "message"
    ],
    "title": "ErrorDetail",
    "type": "object"
  },
  "ErrorResponse": {
    "properties": {
      "error": {
        "$ref": "#/components/schemas/ErrorDetail"
      }
    },
    "required": [
      "error"
    ],
    "title": "ErrorResponse",
    "type": "object"
  },
  "HTTPValidationError": {
    "properties": {
      "detail": {
        "items": {
          "$ref": "#/components/schemas/ValidationError"
        },
        "title": "Detail",
        "type": "array"
      }
    },
    "title": "HTTPValidationError",
    "type": "object"
  },
  "HealthResponse": {
    "properties": {
      "services": {
        "additionalProperties": {
          "type": "string"
        },
        "default": {},
        "title": "Services",
        "type": "object"
      },
      "status": {
        "default": "ok",
        "title": "Status",
        "type": "string"
      }
    },
    "title": "HealthResponse",
    "type": "object"
  },
  "PaperDetail": {
    "properties": {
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
      "added_at": {
        "anyOf": [
          {
            "format": "date-time",
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Added At"
      },
      "authors": {
        "default": [],
        "items": {},
        "title": "Authors",
        "type": "array"
      },
      "chunk_count": {
        "default": 0,
        "title": "Chunk Count",
        "type": "integer"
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
      "external_id": {
        "title": "External Id",
        "type": "string"
      },
      "index_version": {
        "title": "Index Version",
        "type": "string"
      },
      "paper_id": {
        "format": "uuid",
        "title": "Paper Id",
        "type": "string"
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
      "processing_started_at": {
        "anyOf": [
          {
            "format": "date-time",
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Processing Started At"
      },
      "published_at": {
        "anyOf": [
          {
            "format": "date",
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Published At"
      },
      "references": {
        "default": [],
        "items": {},
        "title": "References",
        "type": "array"
      },
      "source": {
        "title": "Source",
        "type": "string"
      },
      "status": {
        "enum": [
          "processing",
          "ready",
          "failed"
        ],
        "title": "Status",
        "type": "string"
      },
      "title": {
        "title": "Title",
        "type": "string"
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
      }
    },
    "required": [
      "paper_id",
      "external_id",
      "source",
      "title",
      "status",
      "index_version"
    ],
    "title": "PaperDetail",
    "type": "object"
  },
  "PaperListResponse": {
    "properties": {
      "items": {
        "items": {
          "$ref": "#/components/schemas/PaperSummary"
        },
        "title": "Items",
        "type": "array"
      }
    },
    "required": [
      "items"
    ],
    "title": "PaperListResponse",
    "type": "object"
  },
  "PaperSummary": {
    "properties": {
      "added_at": {
        "anyOf": [
          {
            "format": "date-time",
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Added At"
      },
      "chunk_count": {
        "default": 0,
        "title": "Chunk Count",
        "type": "integer"
      },
      "paper_id": {
        "format": "uuid",
        "title": "Paper Id",
        "type": "string"
      },
      "references_count": {
        "default": 0,
        "title": "References Count",
        "type": "integer"
      },
      "status": {
        "enum": [
          "processing",
          "ready",
          "failed"
        ],
        "title": "Status",
        "type": "string"
      },
      "title": {
        "title": "Title",
        "type": "string"
      }
    },
    "required": [
      "paper_id",
      "title",
      "status"
    ],
    "title": "PaperSummary",
    "type": "object"
  },
  "SearchRequest": {
    "properties": {
      "limit": {
        "default": 10,
        "maximum": 50.0,
        "minimum": 1.0,
        "title": "Limit",
        "type": "integer"
      },
      "paper_id": {
        "format": "uuid",
        "title": "Paper Id",
        "type": "string"
      },
      "query": {
        "minLength": 1,
        "title": "Query",
        "type": "string"
      }
    },
    "required": [
      "paper_id",
      "query"
    ],
    "title": "SearchRequest",
    "type": "object"
  },
  "SearchResponse": {
    "properties": {
      "query": {
        "title": "Query",
        "type": "string"
      },
      "results": {
        "items": {
          "$ref": "#/components/schemas/SearchResult"
        },
        "title": "Results",
        "type": "array"
      }
    },
    "required": [
      "query",
      "results"
    ],
    "title": "SearchResponse",
    "type": "object"
  },
  "SearchResult": {
    "properties": {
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
      "chunk_id": {
        "format": "uuid",
        "title": "Chunk Id",
        "type": "string"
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
      "paper_id": {
        "format": "uuid",
        "title": "Paper Id",
        "type": "string"
      },
      "score": {
        "title": "Score",
        "type": "number"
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
      "text": {
        "title": "Text",
        "type": "string"
      },
      "title": {
        "title": "Title",
        "type": "string"
      }
    },
    "required": [
      "chunk_id",
      "paper_id",
      "title",
      "score",
      "text"
    ],
    "title": "SearchResult",
    "type": "object"
  },
  "ValidationError": {
    "properties": {
      "ctx": {
        "title": "Context",
        "type": "object"
      },
      "input": {
        "title": "Input"
      },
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
        "title": "Location",
        "type": "array"
      },
      "msg": {
        "title": "Message",
        "type": "string"
      },
      "type": {
        "title": "Error Type",
        "type": "string"
      }
    },
    "required": [
      "loc",
      "msg",
      "type"
    ],
    "title": "ValidationError",
    "type": "object"
  }
} as const

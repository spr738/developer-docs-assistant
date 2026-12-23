# Document search
The assistant indexes Markdown files in the documents directory. BM25 ranks keyword matches. A vector ranking is combined with keyword results using reciprocal rank fusion. Optional sentence embeddings require the semantic dependency. The query endpoint returns excerpts with source paths.

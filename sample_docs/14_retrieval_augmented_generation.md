---
title: "Retrieval-Augmented Generation"
course: "CS-401 · Machine Learning"
lecturer: "Dr. N. Farouk"
language: en
---

# Retrieval-Augmented Generation

*Lecture 8 — grounding a language model in documents it can cite*

## The problem RAG solves

A language model's knowledge is frozen at training time, undated and unattributable. Ask it about a document it has never seen and it will produce something fluent and wrong. Retrieval-augmented generation attacks all three problems at once by retrieving relevant passages at query time and instructing the model to answer only from them.

The consequence people underestimate is that RAG turns a generation problem into a retrieval problem. If the right passage is not in the context, no amount of prompting will save the answer — which is why retrieval quality must be measured separately and first.

## Dense, lexical and hybrid retrieval

Dense retrieval embeds query and passage into a shared vector space and ranks by cosine similarity. It handles paraphrase and cross-language matching well, and fails on rare tokens it never learned: product codes, surnames, chapter numbers.

Lexical retrieval with BM25 scores exact term overlap, weighting rare terms more heavily and saturating term frequency so a word repeated twenty times does not dominate. It is exact where dense retrieval is fuzzy, and useless when the query and the document share no vocabulary.

The two fail in complementary ways, which is why hybrid retrieval beats either alone. Reciprocal rank fusion combines their ranked lists without needing their scores to be comparable: each document scores the sum over retrievers of one divided by k plus its rank, with k conventionally 60. Rank-based fusion is robust precisely because it never has to normalise a BM25 score against a cosine similarity.

## Reranking

A bi-encoder embeds query and document separately, which is what makes pre-computing the index possible, but it also means the two never interact before scoring. A cross-encoder concatenates query and passage and pushes them through a transformer together, so every query token can attend to every passage token.

The accuracy gain is large and the cost is prohibitive at corpus scale — a cross-encoder cannot be pre-computed, so it must run at query time. The standard architecture is therefore two-stage: retrieve a few dozen candidates cheaply, then rerank them with the cross-encoder and keep the top handful.

## Grounding, citation and refusal

Grounding is enforced by the prompt and verified by evaluation, never assumed. The prompt supplies numbered passages and requires an inline marker after every claim; the answer is then checked by confirming that each cited passage really does contain the claim it is attached to.

Refusal is the other half and the half that is usually missing. When the retrieved context does not support an answer the correct output is to say so, in the language of the question. A system evaluated only on questions it can answer will look excellent and hallucinate in production, which is why a serious evaluation set includes questions the corpus cannot answer.

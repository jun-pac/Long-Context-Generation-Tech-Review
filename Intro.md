Retrieval-Augmented Generation (RAG) extends language models by incorporating external documents into the prompt. In practice, this often means concatenating a query with many retrieved passages and letting the model reason over the combined context. While this improves answer quality, it also introduces a significant computational bottleneck: the model must process the entire retrieved context before generating any output.

This cost grows rapidly with context length. During the prefilling stage, self-attention scales quadratically (O(L^2)) with the total number of tokens, making long prompts expensive to process. During decoding, each generated token incurs an additional linear (O(L)) cost. As a result, increasing the number of retrieved documents directly increases both latency and memory usage, even if only a small subset of passages is actually relevant.

This inefficiency motivates a key question in RAG system design: **how much interaction between retrieved documents is actually necessary?** Unlike arbitrary long-context inputs, RAG prompts have a clear structure consisting of a query and multiple independent passages. In many cases, useful information is localized, and full interaction across all documents may be redundant. This observation has led to a range of methods that trade off cross-document interaction for efficiency.

Several representative approaches have been proposed. Methods such as Block Attention reduce cost by restricting attention across passages, effectively preventing documents from interacting directly. Other approaches, such as CacheBlend, attempt to retain some cross-document influence through lightweight mechanisms like cache reuse. A different direction, exemplified by PCED, processes documents separately and combines their outputs during decoding, rather than relying on a single large attention computation.

In addition to these existing approaches, this report considers a simple alternative formulation based on SLM+LM fusion. The idea is to separate the roles of context processing and generation across two models: a smaller model reads the full retrieved context, while a larger model generates outputs without directly attending to the documents. The two are combined through a fused token distribution. This avoids running the large model over long contexts, reducing its prefilling cost, while still leveraging its stronger generative ability. In effect, this approach aims to approximate the behavior of a large model with full context while keeping the prefilling cost closer to that of a smaller model.

This report presents a controlled comparison of these different strategies under a simplified experimental setup. The goal is not to reproduce fully optimized systems, but to make the underlying design choices explicit and to observe how they behave as the number of retrieved documents increases. The evaluation is conducted on HotpotQA with varying context sizes, allowing us to examine how different approximations affect both answer quality and computational cost.


# Description

All methods considered in this report operate on the same input structure. Let ( q ) denote the query and ( D = {d_1, \dots, d_m} ) denote the set of retrieved passages. At each decoding step ( t ), given the previously generated prefix ( y_{<t} ), a model produces logits ( z_t ), which define the next-token distribution

[

p(y_t \mid q, D, y_{<t}) = \text{softmax}(z_t).

]

The differences across methods arise from how they compute ( z_t ), particularly in how they model interactions between retrieved passages and how they allocate computation.

## Full-context baselines

The standard RAG formulation processes the full query together with all retrieved passages using a single model:

[

z_t = f(q, D, y_{<t}).

]

In this report, two such baselines are considered: a 3B parameter model and a 14B parameter model. Both allow unrestricted interaction across all tokens in the input. This means that during the prefilling stage, any passage can attend to any other passage, enabling the model to combine evidence across documents through internal attention.

This formulation provides the strongest setting for multi-document reasoning, especially for tasks such as HotpotQA where answers may depend on multiple pieces of evidence. However, it also incurs the full computational cost of long-context processing. The quadratic complexity of self-attention in the total input length makes this approach increasingly expensive as the number of retrieved passages grows. The difference between the 3B and 14B models therefore primarily reflects a tradeoff between computational cost and representational capacity under the same full-interaction setting.

## Block Attention

Block Attention modifies the full-context formulation by restricting interaction between passages while preserving interaction within each passage and between each passage and the query. The input is partitioned into segments corresponding to the query and individual passages. An attention mask is introduced to prevent tokens from different passages from attending to each other.

Formally, for token positions ( a ) and ( b ), the mask ( M_{ab} ) is defined as

[

M_{ab} =

\begin{cases}

0 & \text{if } a, b \text{ belong to the same passage or the query} \

- \infty & \text{otherwise}

\end{cases}

]

and the attention matrix becomes

[

A = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}} + M \right).

]

The resulting logits can be written as

[

z_t = f^{\text{masked}}(q, D, y_{<t}).

]

This formulation preserves the ability of the model to extract information from each passage in relation to the query, but removes direct passage-to-passage interaction. The underlying assumption is that relevant information can often be localized and that combining evidence explicitly inside the attention mechanism may not always be necessary. By reducing the effective interaction space, this approach can lower memory usage and improve efficiency. However, when the task requires combining information across multiple documents, restricting attention in this way may limit the model’s reasoning capability.

## PCED-style per-passage experts

A more aggressive approximation is to eliminate joint processing of passages altogether and instead process each passage independently. In this formulation, the model is applied separately to each passage together with the query:

[

z_t^{(i)} = f(q, d_i, y_{<t}).

]

The final logits are then obtained by aggregating the outputs:

[

z_t = \sum_{i=1}^{m} \alpha_i z_t^{(i)}, \quad \sum_{i=1}^{m} \alpha_i = 1.

]

In the simplest setting, the weights ( \alpha_i ) are uniform. This formulation removes all internal cross-document interaction and shifts the burden of combining evidence to the aggregation step at the output level. Each forward pass operates on a much smaller context, avoiding the quadratic cost associated with processing all passages jointly.

The effectiveness of this approach depends on whether useful information can be captured within individual passages. When a single passage contains sufficient evidence, independent processing can be effective. However, for tasks that require multi-hop reasoning, where relevant information is distributed across multiple passages, the lack of joint representation may lead to degraded performance.

## SLM+LM fusion (proposed)

The SLM+LM fusion approach considered in this report separates context processing and generation across two models. A smaller model processes the full query and retrieved passages:

[

z_t^{\text{ctx}} = f_{\text{3B}}(q, D, y_{<t}),

]

while a larger model produces logits based only on the query and the generated prefix:

[

z_t^{\text{style}} = f_{\text{14B}}(q, y_{<t}).

]

The final logits are obtained by combining the two:

[

z_t = (1 - \lambda) z_t^{\text{ctx}} + \lambda z_t^{\text{style}}.

]

In this formulation, the smaller model acts as a context processor that incorporates information from the retrieved documents, while the larger model provides a strong prior over fluent and well-structured outputs. The larger model does not directly observe the retrieved passages and therefore avoids the quadratic prefilling cost associated with long-context inputs. The interaction between the two models is mediated through the shared generated prefix and the fused token distribution.

This approach can be interpreted as an alternative factorization of the RAG computation. Instead of modifying attention patterns within a single model or decomposing the input across multiple experts, it redistributes the roles across models of different sizes. The effectiveness of this design depends on whether the context-dependent signals from the smaller model can sufficiently guide the generation of the larger model without requiring it to directly process the full context.

## Relation across methods

These methods reflect different assumptions about the necessity of cross-document interaction. The full-context formulation allows unrestricted interaction at the highest computational cost. Block Attention restricts interaction within the model, preserving only query-mediated connections. Per-passage expert methods remove interaction entirely and rely on output aggregation. The SLM+LM formulation takes a different approach by separating context processing and generation across models, allowing the larger model to operate without direct access to the retrieved documents. As the number of retrieved passages increases, these differences become more pronounced, leading to distinct tradeoffs between efficiency and reasoning capability.
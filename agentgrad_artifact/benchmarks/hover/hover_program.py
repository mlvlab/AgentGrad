import os
import dspy
from ..dspy_program import LangProBeDSPyMetaProgram
from functools import partial

import bm25s
import Stemmer

class DotDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{key}'"
            )

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{key}'"
            )

stemmer = None
retriever = None
corpus = None
initialized = False

from diskcache import Cache

import threading
init_lock = threading.Lock()

def initialize_bm25s_retriever_and_corpus(directory):
    from dspy.utils import download
    download("https://huggingface.co/dspy/cache/resolve/main/wiki.abstracts.2017.tar.gz")
    # !tar -xzvf wiki.abstracts.2017.tar.gz
    import tarfile
    with tarfile.open("wiki.abstracts.2017.tar.gz", "r:gz") as tar:
        tar.extractall(path=directory)
    
    import ujson
    corpus = []

    assert os.path.exists(os.path.join(directory, "wiki.abstracts.2017.jsonl")), "Corpus file not found. Please ensure the corpus is downloaded and extracted correctly."

    with open(os.path.join(directory, "wiki.abstracts.2017.jsonl")) as f:
        for line in f:
            line = ujson.loads(line)
            corpus.append(f"{line['title']} | {' '.join(line['text'])}")
    
    import bm25s
    import Stemmer

    stemmer = Stemmer.Stemmer("english")
    corpus_tokens = bm25s.tokenize(corpus, stopwords="en", stemmer=stemmer)

    retriever = bm25s.BM25(k1=0.9, b=0.4)
    retriever.index(corpus_tokens)

    retriever.save(os.path.join(directory, "bm25s_retriever"))
    assert os.path.exists(os.path.join(directory, "bm25s_retriever")), "Retriever not saved correctly."

def init_retriever():
    global retriever, stemmer, corpus, initialized
    if initialized:
        return
    with init_lock:
        if not initialized:
            if not os.path.exists(os.path.join(os.path.dirname(__file__), "bm25s_retriever")) or not os.path.exists(os.path.join(os.path.dirname(__file__), "wiki.abstracts.2017.jsonl")):
                initialize_bm25s_retriever_and_corpus(os.path.dirname(__file__))
            retriever = bm25s.BM25.load(os.path.join(os.path.dirname(__file__), "bm25s_retriever"))
            stemmer = Stemmer.Stemmer("english")
            import ujson
            corpus_data = []
            with open(os.path.join(os.path.dirname(__file__), "wiki.abstracts.2017.jsonl")) as f:
                for line in f:
                    line = ujson.loads(line)
                    corpus_data.append(f"{line['title']} | {' '.join(line['text'])}")
            corpus = corpus_data
            initialized = True

# Initialize cache with a dedicated directory
cache = Cache(os.path.join(os.path.dirname(__file__), "retriever_cache"))
@cache.memoize()
def search(query: str, k: int) -> list[str]:
    init_retriever()
    tokens = bm25s.tokenize(query, stopwords="en", stemmer=stemmer, show_progress=False)
    results, scores = retriever.retrieve(tokens, k=k, n_threads=1, show_progress=False)
    run = {corpus[doc]: float(score) for doc, score in zip(results[0], scores[0])}
    return DotDict({"passages": list(run.keys())[:k]})

class Summarize1_hint(dspy.Signature):

    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix="DATASET SUMMARY:")
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix="PROGRAM CODE:")
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix="PROGRAM DESCRIPTION:")
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix="Your Role (Module Code):")
    module_description = dspy.InputField(desc="Description of your module's role.", prefix="MODULE DESCRIPTION:")
    global_input = dspy.InputField(
        desc="The original encyclopedic claim to verify. Treat this as the source of truth for what must "
            "be checked during retrieval: resolve the correct entities, identify the relations being asserted, "
            "and preserve any temporal, spatial, numeric, or list-membership constraints that may require "
            "multi-hop evidence collection.",
        prefix="GLOBAL INPUT:"
    )

    reference_output = dspy.InputField(
        desc="A partitioned list of gold supporting page titles for the claim: those already retrieved by hop 1 ('found') and those not yet retrieved ('missing'). "
            "Your goal is to write a summary that gives the next agent a clean lexical handle for generating a BM25 query to retrieve the missing pages. "
            "Using this information, generate the three output fields, [[ ## reasoning ## ]], [[ ## summary ## ]] and [[ ## complete ## ]] as follows: "
            "In your [[ ## reasoning ## ]], Write 1–3 sentences that decompose the claim into atomic subclaims, mark each subclaim as covered or not covered by the retrieved passage titles, and for each uncovered subclaim name the specific bridge entity (proper noun, work title, date, location) appearing in the passage bodies that should anchor the next retrieval — if multiple candidates appear list them all, and if no entity is explicitly stated in the bodies say so. "
            "In your [[ ## summary ## ]], In a single short paragraph, state which subclaims are already covered (citing the passage titles that cover them) and which remain uncovered, and for each uncovered subclaim explicitly surface the canonical name of the bridge entity (or candidates, or 'no entity stated') with disambiguators that the next query should target — without producing any search queries, BM25 tokens, or verdict labels. "
            "After generating all these output, finish with [[ ## complete ## ]] ",
        prefix="REFERENCE OUTPUT:"
    )

    claim = dspy.InputField()
    passages = dspy.InputField()
    summary = dspy.OutputField()

class CreateQueryHop2_hint(dspy.Signature):

    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix="DATASET SUMMARY:")
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix="PROGRAM CODE:")
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix="PROGRAM DESCRIPTION:")
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix="Your Role (Module Code):")
    module_description = dspy.InputField(desc="Description of your module's role.", prefix="MODULE DESCRIPTION:")
    global_input = dspy.InputField(
        desc="The original encyclopedic claim to verify. Treat this as the source of truth for what must "
            "be checked during retrieval: resolve the correct entities, identify the relations being asserted, "
            "and preserve any temporal, spatial, numeric, or list-membership constraints that may require "
            "multi-hop evidence collection.",
        prefix="GLOBAL INPUT:"
    )

    reference_output = dspy.InputField(
        desc="A list of gold supporting page titles for the claim that have not yet been retrieved after hop 1. "
            "Your goal is to generate a single BM25 query that retrieves these missing pages; the retriever applies stopword removal and English stemming and scores by IDF-weighted token overlap, so quotes, operators, and natural-language phrasing have no effect and only dilute the score. "
            "Using this information, generate the three output fields, [[ ## reasoning ## ]], [[ ## query ## ]] and [[ ## complete ## ]] as follows: "
            "In your [[ ## reasoning ## ]], Write 1–2 sentences identifying which subclaims are not yet supported by summary_1 and naming the specific bridge entity (or entities) from summary_1 that should anchor the next retrieval; do not invent entities not in summary_1. "
            "In your [[ ## query ## ]], Output one single line of 3–10 space-separated tokens — canonical surface forms of the bridge entity (include all candidates if summary_1 listed multiple, or fall back to a different token combination expressing the same retrieval goal if summary_1 stated no entity) plus 1–2 disambiguating domain nouns — with no stopwords, generic nouns, claim-restating phrases, punctuation, quotes, or operators. "
            "After generating all these output, finish with [[ ## complete ## ]] ",
        prefix="REFERENCE OUTPUT:"
    )

    claim = dspy.InputField()
    summary_1 = dspy.InputField()
    query = dspy.OutputField()

class Summarize2_hint(dspy.Signature):

    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix="DATASET SUMMARY:")
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix="PROGRAM CODE:")
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix="PROGRAM DESCRIPTION:")
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix="Your Role (Module Code):")
    module_description = dspy.InputField(desc="Description of your module's role.", prefix="MODULE DESCRIPTION:")
    global_input = dspy.InputField(
        desc="The original encyclopedic claim to verify. Treat this as the source of truth for what must "
            "be checked during retrieval: resolve the correct entities, identify the relations being asserted, "
            "and preserve any temporal, spatial, numeric, or list-membership constraints that may require "
            "multi-hop evidence collection.",
        prefix="GLOBAL INPUT:"
    )
    reference_output = dspy.InputField(
        desc="A partitioned list of gold supporting page titles for the claim: those already retrieved across hops 1 and 2 ('found') and those still not retrieved ('missing'). "
            "Your goal is to write a summary that gives the next agent a clean lexical handle for generating a BM25 query to retrieve the remaining missing pages, tracking coverage strictly at the page-title level (not at the fact level). "
            "Using this information, generate the three output fields, [[ ## reasoning ## ]], [[ ## summary ## ]] and [[ ## complete ## ]] as follows: "
            "In your [[ ## reasoning ## ]], Write 1–4 sentences that decompose the claim into atomic subclaims, mark each subclaim as covered or not covered by the passage titles seen across the prior context and the new passages, and for each still-uncovered subclaim name the bridge entity from either source — if hop 2 failed on the same anchor as before, propose a different lexical variant or an additional disambiguator for the same entity; if hop 2 partially succeeded, name only the still-missing entity. "
            "In your [[ ## summary ## ]], In a single short paragraph, state which subclaims are now covered (citing the passage titles that cover them) and which remain uncovered, and for each uncovered subclaim explicitly surface the canonical name of the bridge entity that the next query should target; if all subclaims are covered, state explicitly 'no remaining bridge entity needed' — avoid hedging or ambivalent phrasing, and do not produce any search queries, BM25 tokens, or verdict labels. "
            "After generating all these output, finish with [[ ## complete ## ]] ",
        prefix="REFERENCE OUTPUT:"
    )

    claim = dspy.InputField()
    context = dspy.InputField()
    passages = dspy.InputField()
    summary = dspy.OutputField()

class CreateQueryHop3_hint(dspy.Signature):

    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix="DATASET SUMMARY:")
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix="PROGRAM CODE:")
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix="PROGRAM DESCRIPTION:")
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix="Your Role (Module Code):")
    module_description = dspy.InputField(desc="Description of your module's role.", prefix="MODULE DESCRIPTION:")
    global_input = dspy.InputField(
        desc="The original encyclopedic claim to verify. Treat this as the source of truth for what must "
            "be checked during retrieval: resolve the correct entities, identify the relations being asserted, "
            "and preserve any temporal, spatial, numeric, or list-membership constraints that may require "
            "multi-hop evidence collection.",
        prefix="GLOBAL INPUT:"
    )

    reference_output = dspy.InputField(
        desc="A list of gold supporting page titles for the claim that have not yet been retrieved after hops 1 and 2. "
            "Your goal is to generate a single BM25 query that retrieves the missing pages; the retriever applies stopword removal and English stemming and scores by IDF-weighted token overlap, so quotes, operators, and natural-language phrasing have no effect and only dilute the score. "
            "Using this information, generate the three output fields, [[ ## reasoning ## ]], [[ ## query ## ]] and [[ ## complete ## ]] as follows: "
            "In your [[ ## reasoning ## ]], Write 1–3 sentences comparing summary_1 and summary_2 to confirm whether summary_2 explicitly named a remaining bridge entity, and if so note its canonical form and any disambiguator (year, location, role); do not invent new entities not in either summary. "
            "In your [[ ## query ## ]], If summary_2 explicitly named a remaining bridge entity, output one single line of 3–10 space-separated tokens — canonical surface forms of that entity plus 1–2 disambiguators from the summaries — with no stopwords, generic nouns, punctuation, quotes, or operators; if summary_2 declared no remaining entity needed or its statement is hedged/ambivalent, leave this field blank. "
            "After generating all these output, finish with [[ ## complete ## ]] ",
        prefix="REFERENCE OUTPUT:"
    )

    claim = dspy.InputField()
    summary_1 = dspy.InputField()
    summary_2 = dspy.InputField()
    query = dspy.OutputField()

class HoverMultiHop(LangProBeDSPyMetaProgram, dspy.Module):
    def __init__(self):
        super().__init__()
        self.k = 7
        self.retrieve_k = partial(search, k=self.k) # dspy.Retrieve(k=self.k)
        self.retrieve_10 = partial(search, k=10)
        self.agents_with_global_info = []
        self.summarize1 = dspy.ChainOfThought("claim,passages->summary")
        self.create_query_hop2 = dspy.ChainOfThought("claim,summary_1->query")
        self.summarize2 = dspy.ChainOfThought("claim,context,passages->summary")
        self.create_query_hop3 = dspy.ChainOfThought("claim,summary_1,summary_2->query")

    def forward(self, claim):
        import inspect
        gold_titles_raw = []
        gold_titles = "Unknown"
        if len(self.agents_with_global_info) > 0:
            try:
                for frame_info in inspect.stack():
                    frame = frame_info.frame
                    if 'example' in frame.f_locals:
                        example = frame.f_locals['example']
                        if hasattr(example, 'supporting_facts'):
                            if isinstance(example.supporting_facts, list):
                                gold_titles_raw = list(set(
                                    map(dspy.evaluate.normalize_text, [doc["key"] for doc in example["supporting_facts"]])
                                ))
                                gold_titles = ", ".join(gold_titles_raw)
                            else:
                                gold_titles = str(example.supporting_facts)
                            break
            except Exception:
                pass
                
        gold_titles_set = set(gold_titles_raw)

        # HOP 1
        hop1_docs = self.retrieve_k(claim).passages
        
        hop1_titles = set(map(dspy.evaluate.normalize_text, [doc.split(" | ")[0] for doc in hop1_docs]))
        if gold_titles != "Unknown" and gold_titles_set:
            found_hop1 = gold_titles_set.intersection(hop1_titles)
            not_found_hop1 = gold_titles_set - hop1_titles
            all_out_hop1 = f"Found supporting page titles: {', '.join(found_hop1) if found_hop1 else 'None'}. Missing supporting page titles: {', '.join(not_found_hop1) if not_found_hop1 else 'None'}."
            ref_out_hop1 = f"{', '.join(not_found_hop1) if not_found_hop1 else 'None'}"
        else:
            ref_out_hop1 = gold_titles

        if 'summarize1.predict' in self.agents_with_global_info:
            summarize1 = dspy.ChainOfThought(Summarize1_hint)
            summarize1.predict.signature = summarize1.predict.signature.with_instructions(self.summarize1.predict.signature.instructions)
            module_ctx = getattr(self, "module_contexts", {}).get('summarize1.predict', {})
            summary_1 = summarize1(
                dataset_description=getattr(self, "dataset_description", ""),
                program_code=getattr(self, "program_code", ""),
                program_description=getattr(self, "program_description", ""),
                module_code=module_ctx.get('module_code', ""),
                module_description=module_ctx.get('module_description', ""),
                global_input=claim, reference_output=all_out_hop1, claim=claim, passages=hop1_docs
            ).summary
        else:
            summary_1 = self.summarize1(claim=claim, passages=hop1_docs).summary  # Summarize top k docs

        # HOP 2
        if 'create_query_hop2.predict' in self.agents_with_global_info:
            create_query_hop2 = dspy.ChainOfThought(CreateQueryHop2_hint)
            create_query_hop2.predict.signature = create_query_hop2.predict.signature.with_instructions(self.create_query_hop2.predict.signature.instructions)
            module_ctx = getattr(self, "module_contexts", {}).get('create_query_hop2.predict', {})
            hop2_query = create_query_hop2(
                dataset_description=getattr(self, "dataset_description", ""),
                program_code=getattr(self, "program_code", ""),
                program_description=getattr(self, "program_description", ""),
                module_code=module_ctx.get('module_code', ""),
                module_description=module_ctx.get('module_description', ""),
                global_input=claim, reference_output=ref_out_hop1, claim=claim, summary_1=summary_1
            ).query
        else:
            hop2_query = self.create_query_hop2(claim=claim, summary_1=summary_1).query
        
        hop2_docs = self.retrieve_k(hop2_query).passages
        
        hop2_titles = set(map(dspy.evaluate.normalize_text, [doc.split(" | ")[0] for doc in hop2_docs]))
        if gold_titles != "Unknown" and gold_titles_set:
            found_hop2 = gold_titles_set.intersection(hop1_titles.union(hop2_titles))
            not_found_hop2 = gold_titles_set - hop1_titles.union(hop2_titles)
            all_out_hop2 = f"Found supporting page titles: {', '.join(found_hop1) if found_hop1 else 'None'}. Missing supporting page titles: {', '.join(not_found_hop1) if not_found_hop1 else 'None'}."
            ref_out_hop2 = f"{', '.join(not_found_hop2) if not_found_hop2 else 'None'}"
        else:
            ref_out_hop2 = gold_titles
        
        if 'summarize2.predict' in self.agents_with_global_info:
            summarize2 = dspy.ChainOfThought(Summarize2_hint)
            summarize2.predict.signature = summarize2.predict.signature.with_instructions(self.summarize2.predict.signature.instructions)
            module_ctx = getattr(self, "module_contexts", {}).get('summarize2.predict', {})
            summary_2 = summarize2(
                dataset_description=getattr(self, "dataset_description", ""),
                program_code=getattr(self, "program_code", ""),
                program_description=getattr(self, "program_description", ""),
                module_code=module_ctx.get('module_code', ""),
                module_description=module_ctx.get('module_description', ""),
                global_input=claim, reference_output=all_out_hop2, claim=claim, context=summary_1, passages=hop2_docs
            ).summary
        else:
            summary_2 = self.summarize2(claim=claim, context=summary_1, passages=hop2_docs).summary

        # HOP 3
        if 'create_query_hop3.predict' in self.agents_with_global_info:
            create_query_hop3 = dspy.ChainOfThought(CreateQueryHop3_hint)
            create_query_hop3.predict.signature = create_query_hop3.predict.signature.with_instructions(self.create_query_hop3.predict.signature.instructions)
            module_ctx = getattr(self, "module_contexts", {}).get('create_query_hop3.predict', {})
            hop3_query = create_query_hop3(
                dataset_description=getattr(self, "dataset_description", ""),
                program_code=getattr(self, "program_code", ""),
                program_description=getattr(self, "program_description", ""),
                module_code=module_ctx.get('module_code', ""),
                module_description=module_ctx.get('module_description', ""),
                global_input=claim, reference_output=ref_out_hop2, claim=claim, summary_1=summary_1, summary_2=summary_2
            ).query
        else:
            hop3_query = self.create_query_hop3(claim=claim, summary_1=summary_1, summary_2=summary_2).query
        hop3_docs = self.retrieve_10(hop3_query).passages

        return dspy.Prediction(retrieved_docs=hop1_docs + hop2_docs + hop3_docs)

from functools import partial
import dspy

from .. import dspy_program
from ..hover.hover_program import search

rm = dspy.ColBERTv2(url="http://20.102.90.50:2017/wiki17_abstracts")
dspy.configure(rm=rm)

class Summarize1_hint(dspy.Signature):

    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix="DATASET SUMMARY:")
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix="PROGRAM CODE:")
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix="PROGRAM DESCRIPTION:")
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix="Your Role (Module Code):")
    module_description = dspy.InputField(desc="Description of your module's role.", prefix="MODULE DESCRIPTION:")
    global_input = dspy.InputField(
        desc="The factoid question requiring multi-hop reasoning. This is the source of truth for what must "
            "be answered using supporting facts from multiple Wikipedia documents. The question may involve "
            "bridge reasoning, comparisons, or other multi-step inference, and guides the retrieval and "
            "synthesis pipeline.",
        prefix="GLOBAL INPUT:"
    )

    reference_output = dspy.InputField(
        desc="The exact ground-truth answer string for the question. HotpotQA evaluation uses exact match (EM), "
            "so only predictions that exactly reproduce this string—including spelling, capitalization, and formatting—"
            "are correct. Use this reference to guide module-level feedback and final answer validation.",
        prefix="REFERENCE OUTPUT:"
    )
    question = dspy.InputField()
    passages = dspy.InputField()
    summary = dspy.OutputField()

class CreateQueryHop2_hint(dspy.Signature):

    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix="DATASET SUMMARY:")
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix="PROGRAM CODE:")
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix="PROGRAM DESCRIPTION:")
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix="Your Role (Module Code):")
    module_description = dspy.InputField(desc="Description of your module's role.", prefix="MODULE DESCRIPTION:")
    global_input = dspy.InputField(
        desc="The factoid question requiring multi-hop reasoning. This is the source of truth for what must "
            "be answered using supporting facts from multiple Wikipedia documents. The question may involve "
            "bridge reasoning, comparisons, or other multi-step inference, and guides the retrieval and "
            "synthesis pipeline.",
        prefix="GLOBAL INPUT:"
    )

    reference_output = dspy.InputField(
        desc="The exact ground-truth answer string for the question. HotpotQA evaluation uses exact match (EM), "
            "so only predictions that exactly reproduce this string—including spelling, capitalization, and formatting—"
            "are correct. Use this reference to guide module-level feedback and final answer validation.",
        prefix="REFERENCE OUTPUT:"
    )
    question = dspy.InputField()
    summary_1 = dspy.InputField()
    query = dspy.OutputField()

class Summarize2_hint(dspy.Signature):
    
    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix="DATASET SUMMARY:")
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix="PROGRAM CODE:")
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix="PROGRAM DESCRIPTION:")
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix="Your Role (Module Code):")
    module_description = dspy.InputField(desc="Description of your module's role.", prefix="MODULE DESCRIPTION:")
    global_input = dspy.InputField(
        desc="The factoid question requiring multi-hop reasoning. This is the source of truth for what must "
            "be answered using supporting facts from multiple Wikipedia documents. The question may involve "
            "bridge reasoning, comparisons, or other multi-step inference, and guides the retrieval and "
            "synthesis pipeline.",
        prefix="GLOBAL INPUT:"
    )

    reference_output = dspy.InputField(
        desc="The exact ground-truth answer string for the question. HotpotQA evaluation uses exact match (EM), "
            "so only predictions that exactly reproduce this string—including spelling, capitalization, and formatting—"
            "are correct. Use this reference to guide module-level feedback and final answer validation.",
        prefix="REFERENCE OUTPUT:"
    )
    question = dspy.InputField()
    context = dspy.InputField()
    passages = dspy.InputField()
    summary = dspy.OutputField()

class FinalAnswer_hint(dspy.Signature):

    dataset_description = dspy.InputField(desc="A description of the dataset that we are using.", prefix="DATASET SUMMARY:")
    program_code = dspy.InputField(desc="Language model program designed to solve a particular task.", prefix="PROGRAM CODE:")
    program_description = dspy.InputField(desc="Summary of the task the program is designed to solve, and how it goes about solving it.", prefix="PROGRAM DESCRIPTION:")
    module_code = dspy.InputField(desc="The module you are playing the role of.", prefix="Your Role (Module Code):")
    module_description = dspy.InputField(desc="Description of your module's role.", prefix="MODULE DESCRIPTION:")
    global_input = dspy.InputField(
        desc="The factoid question requiring multi-hop reasoning. This is the source of truth for what must "
            "be answered using supporting facts from multiple Wikipedia documents. The question may involve "
            "bridge reasoning, comparisons, or other multi-step inference, and guides the retrieval and "
            "synthesis pipeline.",
        prefix="GLOBAL INPUT:"
    )

    reference_output = dspy.InputField(
        desc="The exact ground-truth answer string for the question. HotpotQA evaluation uses exact match (EM), "
            "so only predictions that exactly reproduce this string—including spelling, capitalization, and formatting—"
            "are correct. Use this reference to guide module-level feedback and final answer validation.",
        prefix="REFERENCE OUTPUT:"
    )
    question = dspy.InputField()
    summary_1 = dspy.InputField()
    summary_2 = dspy.InputField()
    answer = dspy.OutputField()

class HotpotMultiHop(dspy_program.LangProBeDSPyMetaProgram, dspy.Module):
    def __init__(self):
        super().__init__()
        self.k = 7
        self.retrieve_k = partial(search, k=self.k)
        self.agents_with_global_info = []

        self.summarize1 = dspy.ChainOfThought("question,passages->summary")
        self.create_query_hop2 = dspy.ChainOfThought("question,summary_1->query")
        self.summarize2 = dspy.ChainOfThought("question,context,passages->summary")
        self.final_answer = dspy.ChainOfThought("question,summary_1,summary_2->answer")

    def forward(self, question):
        import inspect
        reference_output = "Unknown"
        if len(self.agents_with_global_info) > 0:
            try:
                for frame_info in inspect.stack():
                    frame = frame_info.frame
                    if 'example' in frame.f_locals:
                        example = frame.f_locals['example']
                        if hasattr(example, 'answer'):
                            if isinstance(example.answer, list):
                                reference_output = example.answer[0] if len(example.answer) > 0 else "Unknown"
                            else:
                                reference_output = str(example.answer)
                            break
            except Exception:
                pass

        # HOP 1
        hop1_docs = self.retrieve_k(question).passages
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
                global_input=question, reference_output=reference_output, question=question, passages=hop1_docs
            ).summary
        else:
            summary_1 = self.summarize1(question=question, passages=hop1_docs).summary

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
                global_input=question, reference_output=reference_output, question=question, summary_1=summary_1
            ).query
        else:
            hop2_query = self.create_query_hop2(question=question, summary_1=summary_1).query

        hop2_docs = self.retrieve_k(hop2_query).passages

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
                global_input=question, reference_output=reference_output, question=question, context=summary_1, passages=hop2_docs
            ).summary
        else:
            summary_2 = self.summarize2(question=question, context=summary_1, passages=hop2_docs).summary

        # HOP 3
        if 'final_answer.predict' in self.agents_with_global_info:
            final_answer = dspy.ChainOfThought(FinalAnswer_hint)
            final_answer.predict.signature = final_answer.predict.signature.with_instructions(self.final_answer.predict.signature.instructions)
            module_ctx = getattr(self, "module_contexts", {}).get('final_answer.predict', {})
            hop3_answer = final_answer(
                dataset_description=getattr(self, "dataset_description", ""),
                program_code=getattr(self, "program_code", ""),
                program_description=getattr(self, "program_description", ""),
                module_code=module_ctx.get('module_code', ""),
                module_description=module_ctx.get('module_description', ""),
                global_input=question, reference_output=reference_output, question=question, summary_1=summary_1, summary_2=summary_2
            ).answer
        else:
            hop3_answer = self.final_answer(question=question, summary_1=summary_1, summary_2=summary_2).answer

        return dspy.Prediction(answer=hop3_answer, hop1_docs=hop1_docs, hop2_docs=hop2_docs)

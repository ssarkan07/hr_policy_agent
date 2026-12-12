"""17 · pipeline — wire the components into ready-to-use agents, and the
ask() flow that drives them.

    ask()       input guardrail (13) -> semantic cache (14) -> agent (16)
                -> output guardrail (13) -> cache store.   The default path
                for app.py / main.py / demo_reliability.py.
    ask_plain() raw agent call, none of the above. evaluate.py + the
                red-team plain baseline only.

Ingestion (09) is separate — the builders connect to the Qdrant collection
it already built, and bootstrap it once only on a completely fresh setup.
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from hr_assistant import config, prompts, thread_memory
from hr_assistant.agent import create_hr_agent, create_reliability_agent
from hr_assistant.guardrails import check_input, check_output
from hr_assistant.llm import get_llm
from hr_assistant.reranker import preload_reranker
from hr_assistant.semantic_cache import SemanticCache
from hr_assistant.tools import (
    NOT_FOUND_SENTINEL,
    create_guarded_search_tool,
    create_search_tool,
    retrieve_and_rerank,
)
from hr_assistant.vector_store import collection_exists, get_retriever, load_vector_store

logger = logging.getLogger(__name__)

INPUT_BLOCKED_MESSAGE = "I can't process that request — it was flagged by the input safety guardrail."
OUTPUT_BLOCKED_MESSAGE = "I can't share that answer as generated — it was flagged by the output safety guardrail."
NOT_FOUND_RESPONSE = (
    "I don't have that information in the company HR policy documents. "
    "I can only help with HR policy questions (leave, work from home, probation, "
    "notice period, reimbursement, code of conduct, holidays, maternity/paternity "
    "leave, travel expenses, and the exit process)."
)
_GREETING_RE = re.compile(
    r"^(hi+|hello+|hey+|hii+|helo|howdy|namaste|good\s+(morning|afternoon|evening)|"
    r"what'?s\s+up|how\s+are\s+you)[\s!.,?]*$",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(
    r"^(thanks?|thank\s+you|thx|ty|ok(ay)?|got\s+it|bye|goodbye)[\s!.,?]*$",
    re.IGNORECASE,
)


def _match_small_talk(question: str) -> str | None:
    """Return a canned HR-assistant response for pure greetings/thanks, or None."""
    text = question.strip()
    if _GREETING_RE.match(text):
        return (
            "Hello! I'm the HR Policy Assistant. How can I help you with company HR "
            "policies today (leave, work from home, probation, notice period, "
            "reimbursement, code of conduct, holidays, maternity/paternity leave, "
            "travel expenses, or the exit process)?"
        )
    if _THANKS_RE.match(text):
        return "You're welcome! Let me know if you have any other questions about company HR policies."
    return None

# Maps id(agent) -> pre-built guarded retriever so ask() / ask_stream() can
# run single-call retrieve-then-generate without a 2-turn ReAct tool loop,
# while still keeping `agent` as a standard LangGraph graph for Studio.
_AGENT_RETRIEVERS: dict[int, object] = {}
_OUTPUT_GUARDRAIL_POOL = ThreadPoolExecutor(max_workers=2)


# ── Builders ──────────────────────────────────────────────────────────────

def _bootstrap_collection(collection_name: str, ingest_fn) -> None:
    """First-run convenience: if the Qdrant collection isn't there yet,
    upload the corpus and ingest once. After that this is a no-op and
    startup is just a connect."""
    if collection_exists(collection_name):
        return
    logger.info("Collection '%s' not found — running first-time ingestion.", collection_name)
    from hr_assistant.ingestion import upload_corpus_to_gcs

    upload_corpus_to_gcs()
    ingest_fn()


def _resolve_checkpointer(checkpointer):
    """None (the default) -> a real InMemorySaver, for the CLI/Streamlit
    path. False -> no checkpointer at all, for studio_graph.py — langgraph
    dev supplies its own persistence and rejects a graph with one already
    baked in. Anything else (a real checkpointer object) passes through."""
    if checkpointer is None:
        return InMemorySaver()
    if checkpointer is False:
        return None
    return checkpointer


def _build_guarded_assistant(collection_name: str, ingest_fn, checkpointer=None):
    """The secure stack: guarded search tool + RELIABILITY_SYSTEM_PROMPT +
    short-term memory + a semantic cache. Returns (agent, cache). ask() adds
    the input/output safety guardrails around this."""
    config.check_api_keys()
    _bootstrap_collection(collection_name, ingest_fn)

    vector_store = load_vector_store(collection_name)
    preload_reranker()
    agent = create_reliability_agent(
        get_llm(), [create_guarded_search_tool(vector_store)], checkpointer=_resolve_checkpointer(checkpointer)
    )
    _AGENT_RETRIEVERS[id(agent)] = get_retriever(
        vector_store,
        k=config.RERANK_CANDIDATE_K,
        filter_categories=config.HR_POLICY_CATEGORIES,
    )
    return agent, SemanticCache()


def build_hr_assistant(checkpointer=None):
    """The app's assistant — the guarded stack against the clean
    `hr_policies` collection. Returns (agent, cache); drive it with ask()."""
    from hr_assistant.ingestion import ingest_hr_policies

    return _build_guarded_assistant(config.QDRANT_COLLECTION_NAME, ingest_hr_policies, checkpointer=checkpointer)


def build_reliability_assistant(checkpointer=None):
    """The same guarded stack against the mixed HR + noise
    `hr_policies_noisy_demo` collection — used by demo_reliability.py,
    redteam_test.py, and studio_graph.py. Returns (agent, cache)."""
    from hr_assistant.ingestion import ingest_noisy_corpus

    return _build_guarded_assistant(config.QDRANT_NOISY_COLLECTION_NAME, ingest_noisy_corpus, checkpointer=checkpointer)


def build_plain_assistant(checkpointer=None):
    """No guardrails at all: the plain search tool + the plain SYSTEM_PROMPT
    + memory. Kept ONLY as the red-team before/after baseline
    (redteam_test.py). Returns a bare agent; drive it with ask_plain()."""
    from hr_assistant.ingestion import ingest_hr_policies

    config.check_api_keys()
    _bootstrap_collection(config.QDRANT_COLLECTION_NAME, ingest_hr_policies)

    vector_store = load_vector_store(config.QDRANT_COLLECTION_NAME)
    return create_hr_agent(
        get_llm(), [create_search_tool(vector_store)], checkpointer=_resolve_checkpointer(checkpointer)
    )


# ── Asking ────────────────────────────────────────────────────────────────

def ask_plain(agent, question: str, thread_id: str = "default-session") -> str:
    """Raw agent call — no safety guardrail, no cache. Used by evaluate.py
    (answer-quality measurement only) and the red-team plain baseline."""
    return thread_memory.invoke_agent(agent, question, thread_id).text


def _run_input_cache_and_retrieve(
    agent,
    cache,
    question: str,
    thread_id: str,
    retriever=None,
) -> tuple[bool, str, str | None, tuple[str, list] | None]:
    """Run input safety screening in parallel with cache lookup + retrieval.

    Hides Model Armor input-check latency (~1-1.5s) behind embedding + Qdrant
    retrieval. Safety is strictly preserved: callers always check `input_ok`
    before using `cached_answer` or `retrieval_result`.
    """
    screen_text = thread_memory.input_text_for_screening(agent, question, thread_id)
    small_talk = _match_small_talk(question)

    def _lookup_and_retrieve():
        if small_talk is not None:
            return small_talk, None
        cached = cache.lookup(question)
        if cached is not None:
            return cached, None
        if retriever is not None:
            return None, retrieve_and_rerank(retriever, question)
        return None, None

    with ThreadPoolExecutor(max_workers=2) as pool:
        input_future = pool.submit(check_input, screen_text)
        data_future = pool.submit(_lookup_and_retrieve)
        input_ok, input_reason = input_future.result()
        cached_answer, retrieval_result = data_future.result() if input_ok else (None, None)

    return input_ok, input_reason, cached_answer, retrieval_result


def _build_single_call_messages(history: list, question: str, formatted_context: str) -> list:
    """Assemble [SystemMessage, *recent_history, HumanMessage(context + question)]."""
    messages = [SystemMessage(content=prompts.SINGLE_CALL_SYSTEM_PROMPT)]
    for msg in history[-6:]:
        if isinstance(msg, (HumanMessage, AIMessage)):
            messages.append(msg)
    messages.append(
        HumanMessage(
            content=(
                f"Use the following retrieved HR policy excerpts to answer the question.\n\n"
                f"{formatted_context}\n\n"
                f"User question: {question}"
            )
        )
    )
    return messages


def _ask_impl(
    agent,
    cache,
    question: str,
    thread_id: str = "default-session",
    retriever=None,
) -> tuple[str, str]:
    """Core ask() flow returning (answer, retrieved_context)."""
    active_retriever = retriever or _AGENT_RETRIEVERS.get(id(agent))
    input_ok, input_reason, cached_answer, retrieval_result = _run_input_cache_and_retrieve(
        agent, cache, question, thread_id, retriever=active_retriever
    )
    logger.info("INPUT GUARDRAIL: %s (%s)", "pass" if input_ok else "block", input_reason)
    if not input_ok:
        # Deliberately not written to memory — the point is to keep the
        # blocked prompt out of the model's context entirely.
        return INPUT_BLOCKED_MESSAGE, ""

    if cached_answer is not None:
        thread_memory.record_turn(agent, thread_id, question, cached_answer)
        return cached_answer, ""

    context_text = ""

    if active_retriever is not None:
        formatted_context, top_docs = (
            retrieval_result if retrieval_result is not None else retrieve_and_rerank(active_retriever, question)
        )
        context_text = "\n\n".join(doc.page_content for doc in top_docs)
        history = thread_memory.get_history_messages(agent, thread_id)

        if formatted_context == NOT_FOUND_SENTINEL and not history:
            answer = NOT_FOUND_RESPONSE
            message = None
        else:
            messages = _build_single_call_messages(history, question, formatted_context)
            message = get_llm().invoke(messages)
            answer = message.text
    else:
        message = thread_memory.invoke_agent(agent, question, thread_id)
        answer = message.text

    if config.ASYNC_OUTPUT_GUARDRAIL:
        def _bg_check(text: str) -> None:
            ok, reason = check_output(text)
            logger.info("OUTPUT GUARDRAIL (async): %s (%s)", "pass" if ok else "block", reason)

        _OUTPUT_GUARDRAIL_POOL.submit(_bg_check, answer)
    else:
        output_ok, output_reason = check_output(answer)
        logger.info("OUTPUT GUARDRAIL: %s (%s)", "pass" if output_ok else "block", output_reason)
        if not output_ok:
            if active_retriever is not None:
                thread_memory.record_turn(agent, thread_id, question, OUTPUT_BLOCKED_MESSAGE)
            elif message is not None:
                thread_memory.overwrite_answer(agent, thread_id, message, OUTPUT_BLOCKED_MESSAGE)
            return OUTPUT_BLOCKED_MESSAGE, context_text

    if active_retriever is not None:
        thread_memory.record_turn(agent, thread_id, question, answer)
    cache.store(question, answer)
    return answer, context_text


def ask(agent, cache, question: str, thread_id: str = "default-session") -> str:
    """Full secure flow: parallel input guardrail + semantic cache ->
    single-call retrieve-then-generate -> output guardrail -> cache store."""
    answer, _context = _ask_impl(agent, cache, question, thread_id=thread_id)
    return answer


def ask_with_context(
    agent,
    cache,
    question: str,
    thread_id: str = "default-session",
    retriever=None,
) -> tuple[str, str]:
    """Same as ask(), also returning the retrieved context for evaluation."""
    return _ask_impl(agent, cache, question, thread_id=thread_id, retriever=retriever)


def ask_stream(agent, cache, question: str, thread_id: str = "default-session", retriever=None):
    """Streaming variant of ask() for interactive UIs (app.py)."""
    active_retriever = retriever or _AGENT_RETRIEVERS.get(id(agent))
    input_ok, input_reason, cached_answer, retrieval_result = _run_input_cache_and_retrieve(
        agent, cache, question, thread_id, retriever=active_retriever
    )
    logger.info("INPUT GUARDRAIL: %s (%s)", "pass" if input_ok else "block", input_reason)
    if not input_ok:
        yield INPUT_BLOCKED_MESSAGE
        return

    if cached_answer is not None:
        thread_memory.record_turn(agent, thread_id, question, cached_answer)
        yield cached_answer
        return

    if active_retriever is None:
        answer, _ = _ask_impl(agent, cache, question, thread_id=thread_id)
        yield answer
        return

    formatted_context, _top_docs = (
        retrieval_result if retrieval_result is not None else retrieve_and_rerank(active_retriever, question)
    )
    history = thread_memory.get_history_messages(agent, thread_id)

    if formatted_context == NOT_FOUND_SENTINEL and not history:
        answer = NOT_FOUND_RESPONSE
        yield answer
    else:
        messages = _build_single_call_messages(history, question, formatted_context)
        chunks: list[str] = []
        for chunk in get_llm().stream(messages):
            text = chunk.text if hasattr(chunk, "text") else str(chunk.content or "")
            if text:
                chunks.append(text)
                yield text
        answer = "".join(chunks)

    if config.ASYNC_OUTPUT_GUARDRAIL:
        def _bg_check_stream(text: str) -> None:
            ok, reason = check_output(text)
            logger.info("OUTPUT GUARDRAIL (async): %s (%s)", "pass" if ok else "block", reason)

        _OUTPUT_GUARDRAIL_POOL.submit(_bg_check_stream, answer)
    else:
        output_ok, output_reason = check_output(answer)
        logger.info("OUTPUT GUARDRAIL: %s (%s)", "pass" if output_ok else "block", output_reason)
        if not output_ok:
            thread_memory.record_turn(agent, thread_id, question, OUTPUT_BLOCKED_MESSAGE)
            return

    thread_memory.record_turn(agent, thread_id, question, answer)
    cache.store(question, answer)


# Backwards-compatible alias — this flow was called ask_reliably() when it
# was reliability-only. The name stays so existing callers and traces don't
# break.
ask_reliably = ask

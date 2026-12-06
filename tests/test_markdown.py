from __future__ import annotations

import hashlib
import json

from dsserver.markdown import ConversationIndex, beijing_stamp, conversation_key

from .conftest import build_app, chat_response, client_for, conversation_files, sequence_handler


def test_filename_stamp_is_beijing_time_to_the_minute():
    assert beijing_stamp("2026-10-20T12:00:59+00:00") == "2026-10-20_2000"
    assert beijing_stamp("2026-10-20T16:30:00Z") == "2026-10-21_0030"
    assert beijing_stamp("") == ""


def test_derived_filenames_separate_similar_titles_by_minute():
    def record(ts: str, question: str) -> dict:
        return {
            "id": question,
            "ts": ts,
            "kind": "chat",
            "request": {"messages": [{"role": "user", "content": question}], "model": "m"},
            "response": {"message": {"role": "assistant", "content": "ok"}},
        }

    records = [
        record("2026-10-20T12:00:00+00:00", "Same question"),
        record("2026-10-20T12:01:00+00:00", "Same question?"),
    ]
    index = ConversationIndex.from_records(records)

    assert {entry.filename for entry in index.conversations} == {
        "2026-10-20_2000-same-question.md",
        "2026-10-20_2001-same-question.md",
    }


def test_image_bytes_do_not_change_conversation_key():
    with_small = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
            ],
        }
    ]
    with_large = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + "A" * 5000}},
            ],
        }
    ]

    # The payload must not participate in identity: same text, different bytes.
    assert conversation_key(with_small) == conversation_key(with_large)


def test_untyped_image_part_has_the_same_identity_as_a_typed_one():
    typed = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
    untyped = [{"role": "user", "content": [{"image_url": {"url": "x"}}]}]

    assert conversation_key(untyped) == conversation_key(typed)


def test_text_only_list_content_keeps_its_historical_signature():
    # Old logs stored list content verbatim, so re-keying them would replay
    # history into new Conversations. Only image-bearing content changes.
    text_only = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    historical_basis = json.dumps(
        {
            "system": None,
            "user": ["user", json.dumps(text_only[0]["content"], ensure_ascii=False, sort_keys=True)],
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    assert conversation_key(text_only) == hashlib.sha1(historical_basis.encode("utf-8")).hexdigest()


def test_image_only_message_has_a_stable_key():
    first = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
    second = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "y"}}]}]

    assert conversation_key(first) == conversation_key(second)


async def test_image_only_title_uses_placeholder(config):
    app = build_app(config, sequence_handler([chat_response("ok")]))
    request = {
        "model": "deepseek-flash",
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
        ],
    }
    async with client_for(app) as client:
        await client.post("/chat/completions", json=request)

    text = conversation_files(config)[0].read_text(encoding="utf-8")
    assert "[图片]" in text
    assert 'data:image' not in text


async def test_repeated_history_is_grouped_into_one_conversation(config):
    app = build_app(config, sequence_handler([chat_response("4"), chat_response("6")]))
    request1 = {
        "model": "deepseek-flash",
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "What is 2+2?"},
        ],
    }
    request2 = {
        "model": "deepseek-flash",
        "messages": request1["messages"]
        + [{"role": "assistant", "content": "4"}, {"role": "user", "content": "And 3+3?"}],
    }
    async with client_for(app) as client:
        await client.post("/chat/completions", json=request1)
        await client.post("/chat/completions", json=request2)

    files = conversation_files(config)
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    body = text.split("## Turn 1", 1)[1]
    assert body.count("What is 2+2?") == 1
    assert body.count("And 3+3?") == 1
    assert "## Turn 2" in body


async def test_injected_and_human_messages_are_labelled(config):
    app = build_app(config, sequence_handler([chat_response("4")]))
    request = {
        "model": "deepseek-flash",
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "What is 2+2?"},
        ],
    }
    async with client_for(app) as client:
        await client.post("/chat/completions", json=request)

    text = conversation_files(config)[0].read_text(encoding="utf-8")
    body = text.split("## Turn 1", 1)[1]
    assert "### Injected (system)" in body
    assert "### Human (user)" in body
    assert "### Assistant" in body
    assert body.index("Be terse.") > body.index("### Injected (system)")
    assert body.index("What is 2+2?") > body.index("### Human (user)")


async def test_a_divergent_topic_starts_a_new_conversation(config):
    app = build_app(config, sequence_handler([chat_response("4"), chat_response("Blue")]))
    request1 = {
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
    }
    request2 = {
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "Favorite color?"}],
    }
    async with client_for(app) as client:
        await client.post("/chat/completions", json=request1)
        await client.post("/chat/completions", json=request2)

    assert len(conversation_files(config)) == 2


async def test_extension_after_a_fork_rejoins_the_original_conversation(config):
    app = build_app(
        config,
        sequence_handler([chat_response("4"), chat_response("5"), chat_response("6")]),
    )
    base_messages = [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "What is 2+2?"},
    ]
    base = {"model": "deepseek-flash", "messages": base_messages}
    fork = {"model": "deepseek-flash", "messages": list(base_messages)}
    extended = {
        "model": "deepseek-flash",
        "messages": base_messages
        + [{"role": "assistant", "content": "4"}, {"role": "user", "content": "And 3+3?"}],
    }
    async with client_for(app) as client:
        await client.post("/chat/completions", json=base)
        await client.post("/chat/completions", json=fork)
        await client.post("/chat/completions", json=extended)

    files = conversation_files(config)
    assert len(files) == 2
    original = next(path for path in files if "-b2" not in path.name)
    assert "## Turn 2" in original.read_text(encoding="utf-8")


async def test_index_lists_all_conversations(config):
    app = build_app(config, sequence_handler([chat_response("4"), chat_response("Blue")]))
    async with client_for(app) as client:
        await client.post("/chat/completions", json={"messages": [{"role": "user", "content": "Q1"}]})
        await client.post("/chat/completions", json={"messages": [{"role": "user", "content": "Q2"}]})

    index = config.index_path.read_text(encoding="utf-8")
    for path in conversation_files(config):
        assert path.name in index


async def test_non_ascii_topic_keeps_a_readable_filename(config):
    app = build_app(config, sequence_handler([chat_response("你好")]))
    async with client_for(app) as client:
        await client.post("/chat/completions", json={"messages": [{"role": "user", "content": "你好世界"}]})

    files = conversation_files(config)
    assert len(files) == 1
    assert "你好世界" in files[0].name

//! Wire tests use a real TCP pair and controlled token fragments. No GPU required.
use super::{
    api::{self, Protocol::*},
    json::{self, Json},
    output::Reply,
    tools::Style,
};
use std::{
    io::Read,
    net::{TcpListener, TcpStream},
};

const CHAT: &str = r#"{"messages":[{"role":"user","content":"Use read"}],"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","required":["file"],"properties":{"file":{"type":"string"}},"additionalProperties":false}}}]}"#;
const RESP: &str = r#"{"input":"Use read","tools":[{"type":"function","name":"read","parameters":{"type":"object"}}],"store":false}"#;
const MSG: &str = r#"{"model":"test","messages":[{"role":"user","content":"Use read"}],"tools":[{"name":"read","input_schema":{"type":"object"}}],"max_tokens":88}"#;
const CALL: &str = r#"<|tool_call_start|>[read(file="a.txt")]<|tool_call_end|>"#;

fn reply(
    proto: api::Protocol,
    body: &str,
    stream: bool,
    tokens: &str,
    width: usize,
    stop: bool,
) -> (u16, String) {
    let mut r = api::request(body, proto, "test").unwrap();
    r.stream = stream;
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut server, _) = listener.accept().unwrap();
    let mut w = Reply::new(7, "test", &mut r, false, Some(Style::Liquid));
    w.start(&mut server, 20).unwrap();
    for b in tokens.as_bytes().chunks(width) {
        if w.token(&mut server, b).unwrap() {
            break;
        }
    }
    w.finish(&mut server, 20, 3, 8, stop).unwrap();
    drop(server);
    let mut out = String::new();
    client.read_to_string(&mut out).unwrap();
    let (headers, body) = out.split_once("\r\n\r\n").unwrap();
    if stream {
        for line in body.lines().filter_map(|l| l.strip_prefix("data: ")) {
            if line != "[DONE]" {
                json::parse(line).unwrap();
            }
        }
    } else {
        json::parse(body).unwrap();
    }
    (headers[9..12].parse().unwrap(), body.to_string())
}
#[test]
fn native_calls_and_reasoning_across_boundaries() {
    for n in [1, 2, 5, 17, 100] {
        for (p, body, kind) in [
            (Chat, CHAT, "tool_calls"),
            (Responses, RESP, "function_call"),
            (Messages, MSG, "tool_use"),
        ] {
            for stream in [false, true] {
                let (status, data) = reply(
                    p,
                    body,
                    stream,
                    &format!("<think>hidden</think>hi🌊{CALL}"),
                    n,
                    true,
                );
                assert_eq!(status, 200);
                assert!(
                    data.contains(kind) && data.contains("a.txt") && data.contains("🌊"),
                    "{data}"
                );
                assert!(!data.contains("<|tool_"));
                if p != Chat {
                    assert!(!data.contains("hidden") && !data.contains("[DONE]"));
                }
                if stream {
                    assert!(data.contains(match p {
                        Chat => "data: [DONE]",
                        Responses => "event: response.completed",
                        _ => "event: message_stop",
                    }));
                }
            }
        }
    }
}
#[test]
fn reject_invalid_or_incomplete_tool_data() {
    for bad in [
        "[read()]",
        "[read(file=1)]",
        "[read(file='x',admin=True)]",
        "[other()]",
        "[read(file=run())]",
        "[read(file='x'),other()]",
    ] {
        let (status, d) = reply(
            Chat,
            CHAT,
            false,
            &format!("<|tool_call_start|>{bad}<|tool_call_end|>"),
            1,
            true,
        );
        assert_eq!(status, 400);
        assert!(!d.contains("tool_calls"));
    }
    for bad in [
        "[read(file='x')]",
        "<think><|tool_call_start|>[read(file='x')]<|tool_call_end|></think>OK",
        "<|tool_call_start|>[read(file='x')]",
    ] {
        let (_, d) = reply(Chat, CHAT, true, bad, 1, false);
        assert!(!d.contains("tool_calls"));
    }
}
#[test]
fn qwen_and_parallel_choices() {
    let mut r = api::request(CHAT, Chat, "test").unwrap();
    let s = r#"<tool_call>{"name":"read","arguments":{"file":"a"}}</tool_call>"#;
    let two = format!("{s}\n{s}");
    let calls = r.tools.decode(Style::Qwen, &two).unwrap();
    assert_eq!(calls.len(), 2);
    let replay = Style::Liquid.history(&calls);
    assert_eq!(r.tools.decode(Style::Liquid, &replay).unwrap().len(), 2);
    r.tools.single = true;
    assert!(r.tools.decode(Style::Qwen, &two).is_err());
    assert!(r.tools.decode(Style::Liquid, &replay).is_err());
}
#[test]
fn stateless_histories_and_compaction() {
    for (p, b) in [
        (
            Chat,
            r#"{"tools":[],"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":"{}"}}]},{"role":"tool","tool_call_id":"a","content":"VALUE"},{"role":"user","content":"Summarize"}]}"#,
        ),
        (
            Responses,
            r#"{"input":[{"role":"user","content":[{"type":"input_text","text":"Q"}]},{"type":"function_call","name":"read","arguments":"{}","call_id":"a"},{"type":"function_call_output","call_id":"a","output":[{"type":"input_text","text":"VALUE"}]},{"role":"user","content":"Summarize"}]}"#,
        ),
        (
            Messages,
            r#"{"model":"test","max_tokens":50,"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":[{"type":"tool_use","id":"a","name":"read","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"VALUE"},{"type":"text","text":"Summarize"}]}]}"#,
        ),
    ] {
        let r = api::request(b, p, "test").unwrap();
        for name in ["lfm2moe", "qwen3"] {
            let t = crate::Tokenizer::new_for_test(
                vec!["bos".into(), "eos".into()],
                vec![],
                vec![],
                Some(0),
                1,
                true,
                false,
                crate::tokenizer::PreTokenizerKind::Llama3,
                name,
                true,
            );
            let (text, active) = r.input.render(&t, None, &r.tools).unwrap();
            assert!(active.is_none());
            assert!(text.contains("read") && text.contains("VALUE") && text.contains("Summarize"));
            assert!(text.find("VALUE").unwrap() < text.find("Summarize").unwrap());
            assert!(text.ends_with("<|im_start|>assistant\n"));
        }
        assert!(api::request(&b.replacen("\"a\"", "\"z\"", 1), p, "test").is_err());
    }
}
#[test]
fn namespace_and_json_round_trip() {
    let b = r#"{"input":"hi","tools":[{"type":"namespace","name":"fs","tools":[{"type":"function","name":"read"}]}]}"#;
    let r = api::request(b, Responses, "test").unwrap();
    assert_eq!(r.tools.namespaces.get("fs__read").unwrap().0, "fs");
    let j = json::parse(r#"{"fun\nkey":[1.2,true,null,{"s":"\"\\🐦"}]}"#).unwrap();
    assert_eq!(json::parse(&j.to_string()).unwrap(), j);
    assert!(matches!(j, Json::Object(_)));
}

#[test]
fn stop_sequence_is_reported_in_both_messages_modes() {
    let body = MSG.replace(
        "\"max_tokens\":88",
        r#""max_tokens":88,"stop_sequences":["end🌊"]"#,
    );
    for stream in [false, true] {
        let (status, data) = reply(Messages, &body, stream, "beforeend🌊hidden", 2, true);
        assert_eq!(status, 200);
        assert!(data.contains(r#""stop_reason":"stop_sequence","stop_sequence":"end🌊""#));
        assert!(!data.contains("hidden"));
    }
}
#[test]
fn final_tool_result_without_a_system_prompt() {
    let body = r#"{"messages":[{"role":"user","content":"Find the code"},
        {"role":"assistant","tool_calls":[{"id":"a","function":{"name":"lookup","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"a","content":"DATA"}]}"#;
    let render = |s: &str, arch: &str| {
        let r = api::request(s, Chat, "test").unwrap();
        let t = crate::Tokenizer::new_for_test(
            vec!["bos".into(), "eos".into()],
            vec![],
            vec![],
            Some(0),
            1,
            true,
            false,
            crate::tokenizer::PreTokenizerKind::Llama3,
            arch,
            true,
        );
        r.input.render(&t, None, &r.tools).unwrap().0
    };
    let notice = "The tool call is complete.";
    let text = render(body, "lfm2moe");
    assert!(text.contains(notice));
    assert!(text.ends_with("<|im_start|>tool\nDATA<|im_end|>\n<|im_start|>assistant\n"));
    assert!(!render(body, "qwen3").contains(notice));
    assert!(!render(body, "lfm2").contains(notice));
    let sys = body.replace(
        "[{\"role\":\"user\"",
        r#"[{"role":"system","content":"Reply in German"},{"role":"user""#,
    );
    let text = render(&sys, "lfm2moe");
    assert!(!text.contains(notice) && text.contains("Reply in German"));
    let next = body.replace(
        r#""DATA"}]"#,
        r#""DATA"},{"role":"user","content":"A new task"}]"#,
    );
    assert!(!render(&next, "lfm2moe").contains(notice));
    let more = body.replace(
        r#""messages":"#,
        r#""tools":[{"type":"function","function":{"name":"next"}}],"messages":"#,
    );
    let text = render(&more, "lfm2moe");
    assert!(text.contains("List of tools") && !text.contains(notice));
}
#[test]
fn reorder_parallel_results_by_id() {
    let b = r#"{"messages":[{"role":"user","content":"Get forecasts"},
        {"role":"assistant","tool_calls":[{"id":"first","function":{"name":"weather","arguments":"{}"}},{"id":"second","function":{"name":"weather","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"second","content":"rain"},
        {"role":"tool","tool_call_id":"first","content":"sun"}]}"#;
    let r = api::request(b, Chat, "test").unwrap();
    let t = crate::Tokenizer::new_for_test(
        vec!["bos".into(), "eos".into()],
        vec![],
        vec![],
        Some(0),
        1,
        true,
        false,
        crate::tokenizer::PreTokenizerKind::Llama3,
        "lfm2moe",
        true,
    );
    let (text, _) = r.input.render(&t, None, &r.tools).unwrap();
    assert!(text.find("sun").unwrap() < text.find("rain").unwrap());
    let missing = b.replace("\"first\",\"content\"", "\"second\",\"content\"");
    assert!(api::request(&missing, Chat, "test").is_err());
}
#[test]
fn tool_limits_and_rejected_formats() {
    let bad = CHAT.replace(
        r#""messages":"#,
        r#""response_format":{"type":"json_schema"},"messages":"#,
    );
    assert!(api::request(&bad, Chat, "test").is_err());
    let oversized = format!("{}{}", super::tools::LFM_START, "X".repeat(128 * 1024));
    let (status, data) = reply(Chat, CHAT, false, &oversized, 4096, false);
    assert_eq!(status, 400);
    assert!(!data.contains("tool_calls"));
}
#[test]
fn delayed_request_body_does_not_erase_auth_error() {
    use std::io::Write;
    use std::net::Shutdown;
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (socket, _) = listener.accept().unwrap();
    let worker = std::thread::spawn(move || {
        let cfg = super::Config {
            key: Some("test".into()),
            ..Default::default()
        };
        super::Shared::new("test".into(), &cfg).route(socket);
    });
    client.write_all(b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nx-api-key: wrong\r\n\r\n").unwrap();
    std::thread::sleep(std::time::Duration::from_millis(10));
    let _ = client.write_all(b"{}");
    let _ = client.shutdown(Shutdown::Write);
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    worker.join().unwrap();
    assert!(response.starts_with("HTTP/1.1 401"));
    assert!(response.contains("authentication_error"));
}

#[test]
fn forced_string_prefix_does_not_supply_values() {
    let b = CHAT.replacen(
        "\"messages\":",
        "\"tool_choice\":\"required\",\"messages\":",
        1,
    );
    let r = api::request(&b, Chat, "test").unwrap();
    let prefix = r.tools.prefix(Style::Liquid);
    assert_eq!(prefix, "<|tool_call_start|>[read(file=\"");
    let q = r.tools.prefix(Style::Qwen);
    let qcall = r
        .tools
        .decode(Style::Qwen, &format!("{q}path.txt\"}}}}</tool_call>"))
        .unwrap();
    assert_eq!(qcall[0].args["file"], Json::Str("path.txt".into()));
    let (status, data) = reply(Chat, &b, false, "notes.txt\")]<|tool_call_end|>", 1, true);
    assert_eq!(status, 200);
    assert!(data.contains("notes.txt"));
    let (_, data) = reply(Chat, &b, false, "notes", 1, false);
    assert!(data.contains("\"length\"") && !data.contains("\"tool_calls\""));
    let auto = api::request(CHAT, Chat, "test").unwrap();
    assert_eq!(auto.tools.prefix(Style::Liquid), "");
}

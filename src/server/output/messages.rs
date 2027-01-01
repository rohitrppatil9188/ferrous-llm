use super::*;
impl Wire {
    fn message(&self, content: &str, stop: &str, sequence: &str, input: usize, n: usize) -> String {
        format!(
            r#"{{"id":"msg_{}","type":"message","role":"assistant","model":{},"content":[{content}],"stop_reason":{stop},"stop_sequence":{sequence},"usage":{{"input_tokens":{input},"output_tokens":{n}}}}}"#,
            self.uid, self.model
        )
    }
    pub(super) fn message_start(&self, s: &mut TcpStream, prompt: usize) -> io::Result<()> {
        named(
            s,
            "message_start",
            &format!(
                r#"{{"type":"message_start","message":{}}}"#,
                self.message("", "null", "null", prompt, 0)
            ),
        )
    }
    pub(super) fn message_end(
        &self,
        s: &mut TcpStream,
        u: Usage,
        calls: &[Call],
        matched: Option<&str>,
    ) -> io::Result<()> {
        let sequence = matched.map(quote).unwrap_or_else(|| "null".into());
        let reason = if !calls.is_empty() {
            "tool_use"
        } else if matched.is_some() {
            "stop_sequence"
        } else if u.stop {
            "end_turn"
        } else {
            "max_tokens"
        };
        let mut blocks = Vec::new();
        if !self.content.is_empty() {
            blocks.push(format!(
                r#"{{"type":"text","text":{}}}"#,
                quote(&self.content)
            ));
            if self.stream {
                named(
                    s,
                    "content_block_stop",
                    r#"{"type":"content_block_stop","index":0}"#,
                )?;
            }
        }
        for (i, c) in calls.iter().enumerate() {
            let j = blocks.len();
            let fields = format!(
                r#""type":"tool_use","id":"toolu_{}_{i}","name":{}"#,
                self.uid,
                quote(&c.name)
            );
            let args = c.json();
            if self.stream {
                named(
                    s,
                    "content_block_start",
                    &format!(
                        r#"{{"type":"content_block_start","index":{j},"content_block":{{{fields},"input":{{}}}}}}"#
                    ),
                )?;
                named(
                    s,
                    "content_block_delta",
                    &format!(
                        r#"{{"type":"content_block_delta","index":{j},"delta":{{"type":"input_json_delta","partial_json":{}}}}}"#,
                        quote(&args)
                    ),
                )?;
                named(
                    s,
                    "content_block_stop",
                    &format!(r#"{{"type":"content_block_stop","index":{j}}}"#),
                )?;
            }
            blocks.push(format!(r#"{{{fields},"input":{args}}}"#));
        }
        if self.stream {
            named(
                s,
                "message_delta",
                &format!(
                    r#"{{"type":"message_delta","delta":{{"stop_reason":"{reason}","stop_sequence":{sequence}}},"usage":{{"output_tokens":{}}}}}"#,
                    u.n
                ),
            )?;
            named(s, "message_stop", r#"{"type":"message_stop"}"#)
        } else {
            http::send(
                s,
                200,
                &self.message(&blocks.join(","), &quote(reason), &sequence, u.prompt, u.n),
                false,
            )
        }
    }
}

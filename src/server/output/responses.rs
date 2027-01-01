use super::*;
impl Wire {
    pub(super) fn ev(&mut self, s: &mut TcpStream, event: &str, fields: &str) -> io::Result<()> {
        let seq = self.seq;
        self.seq += 1;
        named(
            s,
            event,
            &format!(r#"{{"type":"{event}","sequence_number":{seq},{fields}}}"#),
        )
    }
    fn response(&self, status: &str, output: &str, usage: &str) -> String {
        let reason = if status == "incomplete" {
            r#"{"reason":"max_output_tokens"}"#
        } else {
            "null"
        };
        format!(
            r#"{{"id":"resp_{}","object":"response","created_at":{},"status":"{status}","model":{},"output":[{output}],"usage":{usage},"error":null,"incomplete_details":{reason},"store":false}}"#,
            self.uid, self.created, self.model
        )
    }
    pub(super) fn response_start(&mut self, s: &mut TcpStream) -> io::Result<()> {
        let body = format!(r#""response":{}"#, self.response("in_progress", "", "null"));
        self.ev(s, "response.created", &body)?;
        self.ev(s, "response.in_progress", &body)
    }
    pub(super) fn open_text(&mut self, s: &mut TcpStream) -> io::Result<()> {
        let id = format!("msg_{}", self.uid);
        self.ev(s,"response.output_item.added",&format!(r#""output_index":0,"item":{{"id":"{id}","type":"message","status":"in_progress","role":"assistant","content":[]}}"#))?;
        self.ev(s,"response.content_part.added",&format!(r#""item_id":"{id}","output_index":0,"content_index":0,"part":{{"type":"output_text","text":"","annotations":[]}}"#))
    }
    pub(super) fn response_end(
        &mut self,
        s: &mut TcpStream,
        u: Usage,
        calls: &[Call],
        tools: &Tools,
    ) -> io::Result<()> {
        let usage = format!(
            r#"{{"input_tokens":{},"output_tokens":{},"total_tokens":{},"input_tokens_details":{{"cached_tokens":{}}}}}"#,
            u.prompt,
            u.n,
            u.prompt + u.n,
            u.cached
        );
        let status = if u.stop || !calls.is_empty() {
            "completed"
        } else {
            "incomplete"
        };
        let mut items = Vec::new();
        if !self.content.is_empty() || calls.is_empty() {
            let id = format!("msg_{}", self.uid);
            let text = quote(&self.content);
            let part = format!(r#"{{"type":"output_text","text":{text},"annotations":[]}}"#);
            let item = format!(
                r#"{{"id":"{id}","type":"message","status":"{status}","role":"assistant","content":[{part}]}}"#
            );
            if self.stream {
                if self.content.is_empty() {
                    self.open_text(s)?;
                }
                let pos = format!(r#""item_id":"{id}","output_index":0,"content_index":0"#);
                self.ev(
                    s,
                    "response.output_text.done",
                    &format!(r#"{pos},"text":{text}"#),
                )?;
                self.ev(
                    s,
                    "response.content_part.done",
                    &format!(r#"{pos},"part":{part}"#),
                )?;
                self.ev(
                    s,
                    "response.output_item.done",
                    &format!(r#""output_index":0,"item":{item}"#),
                )?;
            }
            items.push(item);
        }
        for (i, c) in calls.iter().enumerate() {
            let j = items.len();
            let id = format!("fc_{}_{i}", self.uid);
            let (name, namespace) = match tools.namespaces.get(&c.name) {
                Some((ns, n)) => (n, format!(r#","namespace":{}"#, quote(ns))),
                None => (&c.name, String::new()),
            };
            let fields = format!(
                r#""id":"{id}","type":"function_call","call_id":"call_{}_{i}","name":{}{namespace}"#,
                self.uid,
                quote(name)
            );
            let args = quote(&c.json());
            let item = format!(r#"{{{fields},"status":"completed","arguments":{args}}}"#);
            if self.stream {
                self.ev(s,"response.output_item.added",&format!(r#""output_index":{j},"item":{{{fields},"status":"in_progress","arguments":""}}"#))?;
                self.ev(
                    s,
                    "response.function_call_arguments.delta",
                    &format!(r#""item_id":"{id}","output_index":{j},"delta":{args}"#),
                )?;
                self.ev(
                    s,
                    "response.function_call_arguments.done",
                    &format!(
                        r#""item_id":"{id}","output_index":{j},"name":{},"arguments":{args}"#,
                        quote(name)
                    ),
                )?;
                self.ev(
                    s,
                    "response.output_item.done",
                    &format!(r#""output_index":{j},"item":{item}"#),
                )?;
            }
            items.push(item);
        }
        let body = self.response(status, &items.join(","), &usage);
        if self.stream {
            self.ev(
                s,
                &format!("response.{status}"),
                &format!(r#""response":{body}"#),
            )
        } else {
            http::send(s, 200, &body, false)
        }
    }
}

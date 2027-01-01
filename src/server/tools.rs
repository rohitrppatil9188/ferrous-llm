//! Model-specific function syntax. Only advertised functions can be returned.
//! This module handles data, never executes code or calls a local tool.
use super::{
    api::{Object, boolean, field, object, string},
    json::{self, Json, Result, quote},
};

pub(super) const LFM_START: &str = "<|tool_call_start|>";
pub(super) const LFM_END: &str = "<|tool_call_end|>";
pub(super) const Q_START: &str = "<tool_call>";
pub(super) const Q_END: &str = "</tool_call>";

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Style {
    Liquid,
    Qwen,
}
impl Style {
    pub fn for_arch(arch: &str) -> Result<Self> {
        match arch {
            "lfm2" | "lfm2moe" => Ok(Self::Liquid),
            "qwen3" | "qwen3moe" | "qwen2" => Ok(Self::Qwen),
            _ => Err("No native function template for this architecture"),
        }
    }
    pub fn markers(self) -> (&'static str, &'static str) {
        if self == Self::Liquid {
            (LFM_START, LFM_END)
        } else {
            (Q_START, Q_END)
        }
    }
    pub fn history(self, calls: &[Call]) -> String {
        match self {
            Self::Liquid => {
                let calls = calls
                    .iter()
                    .map(|c| {
                        let args = c
                            .args
                            .iter()
                            .map(|(k, v)| format!("{k}={v}"))
                            .collect::<Vec<_>>()
                            .join(", ");
                        format!("{}({args})", c.name)
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{LFM_START}[{calls}]{LFM_END}")
            }
            Self::Qwen => calls
                .iter()
                .map(|c| {
                    format!(
                        "{Q_START}\n{{\"name\":{},\"arguments\":{}}}\n{Q_END}",
                        quote(&c.name),
                        c.json()
                    )
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct Call {
    pub name: String,
    pub args: Object,
}
impl Call {
    pub fn json(&self) -> String {
        Json::Object(self.args.clone()).to_string()
    }
    pub fn parse(function: &Object) -> Result<Self> {
        let name = valid_name(field(function, "name").ok_or("Missing function name")?)?;
        let args = match field(function, "arguments") {
            Some(Json::Str(s)) => object(&json::parse(s)?)?.clone(),
            Some(Json::Object(o)) => o.clone(),
            _ => return Err("Function arguments must be an object"),
        };
        Ok(Self {
            name: name.into(),
            args,
        })
    }
}
pub(super) fn valid_name(v: &Json) -> Result<&str> {
    let n = string(v)?;
    if n.is_empty()
        || n.len() > 128
        || !n
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
    {
        return Err("Invalid function name");
    }
    Ok(n)
}
#[derive(Default, Debug)]
pub(super) struct Tools {
    pub defs: Object,
    pub required: bool,
    pub single: bool,
    pub namespaces: std::collections::BTreeMap<String, (String, String)>,
}
// Preserve the usual function signature order in model prompts. Alphabetical
// JSON put "additionalProperties" before "properties", which smaller models
// sometimes copied as an argument name. This is only for the prompt, never
// used to rewrite an argument or a client-visible response.
fn signature(v: &Json) -> String {
    match v {
        Json::Object(o) => {
            let mut pairs = o.iter().collect::<Vec<_>>();
            let keys = [
                "type",
                "function",
                "name",
                "description",
                "parameters",
                "properties",
                "required",
                "additionalProperties",
            ];
            pairs.sort_by_key(|(k, _)| keys.iter().position(|s| s == k).unwrap_or(keys.len()));
            let values = pairs
                .into_iter()
                .map(|(k, v)| format!("{}: {}", quote(k), signature(v)))
                .collect::<Vec<_>>();
            format!("{{{}}}", values.join(", "))
        }
        Json::Array(a) => format!(
            "[{}]",
            a.iter().map(signature).collect::<Vec<_>>().join(", ")
        ),
        _ => v.to_string(),
    }
}
impl Tools {
    pub fn parse(o: &Object) -> Result<Self> {
        let mut defs = Object::new();
        if let Some(v) = field(o, "tools") {
            let Json::Array(tools) = v else {
                return Err("Expected tools array");
            };
            if tools.len() > 128 {
                return Err("Too many tools");
            }
            for tool in tools {
                let t = object(tool)?;
                if field(t, "type").map(string).transpose()? != Some("function") {
                    return Err("Only function tools are supported");
                }
                let f = object(field(t, "function").ok_or("Missing function definition")?)?;
                let name = valid_name(field(f, "name").ok_or("Missing function name")?)?;
                if let Some(desc) = field(f, "description") {
                    string(desc)?;
                }
                if let Some(schema) = field(f, "parameters") {
                    let schema = object(schema)?;
                    if let Some(kind) = field(schema, "type") {
                        if string(kind)? != "object" {
                            return Err("Expected an object parameter schema");
                        }
                    }
                    if let Some(p) = field(schema, "properties") {
                        object(p)?;
                    }
                    if let Some(req) = field(schema, "required") {
                        let Json::Array(a) = req else {
                            return Err("Expected required array");
                        };
                        for k in a {
                            string(k)?;
                        }
                    }
                }
                if defs.insert(name.to_owned(), tool.clone()).is_some() {
                    return Err("Duplicate function name");
                }
            }
        }
        let mut required = false;
        match field(o, "tool_choice") {
            None => (),
            Some(Json::Str(s)) if s == "none" => defs.clear(),
            Some(Json::Str(s)) if s == "auto" => (),
            Some(Json::Str(s)) if s == "required" => required = true,
            Some(Json::Object(c)) => {
                if field(c, "type").map(string).transpose()? != Some("function") {
                    return Err("Expected function choice");
                }
                let f = object(field(c, "function").ok_or("Missing choice")?)?;
                let n = valid_name(field(f, "name").ok_or("Missing tool name")?)?;
                defs.retain(|k, _| k == n);
                required = true;
            }
            _ => return Err("Invalid tool_choice"),
        }
        if required && defs.is_empty() {
            return Err("Selected tool not available");
        }
        Ok(Self {
            defs,
            required,
            single: boolean(o, "parallel_tool_calls")? == Some(false),
            ..Self::default()
        })
    }
    pub fn system(&self, style: Style, system: Option<&str>) -> Option<String> {
        if self.defs.is_empty() {
            return system.map(str::to_owned);
        }
        let mut s = system.unwrap_or("").to_owned();
        if !s.is_empty() {
            s.push('\n');
        }
        if self.single {
            s.push_str("Call at most one function at a time.\n");
        }
        if self.required {
            s.push_str("You must call a function now.\n");
        }
        let defs = self.defs.values().map(signature).collect::<Vec<_>>();
        match style {
            Style::Liquid => s.push_str(&format!("List of tools: [{}]", defs.join(", "))),
            Style::Qwen => {
                s.push_str("\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n");
                s.push_str("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
                s.push_str(&defs.join("\n"));
                s.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n");
                s.push_str("<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
            }
        }
        Some(s)
    }
    pub fn prefix(&self, style: Style) -> String {
        if !self.required {
            return String::new();
        }
        let mut s = style.markers().0.to_owned();
        if style == Style::Liquid {
            s.push('[');
        } else {
            s.push('\n');
        }
        if self.defs.len() == 1 {
            let name = self.defs.keys().next().unwrap();
            // Begin the first mandatory string literal when its key is known.
            // Only schema syntax is supplied. The model generates every value.
            let key = required_string(&self.defs[name]);
            match style {
                Style::Liquid => {
                    s.push_str(&format!("{name}("));
                    if let Some(k) = key {
                        s.push_str(&format!("{k}=\""));
                    }
                }
                Style::Qwen => {
                    s.push_str(&format!("{{\"name\":{},\"arguments\":", quote(name)));
                    if let Some(k) = key {
                        s.push_str(&format!("{{{}:\"", quote(k)));
                    }
                }
            }
        }
        s
    }
    fn validate(&self, c: &Call) -> Result<()> {
        let def = object(self.defs.get(&c.name).ok_or("Unadvertised tool name")?)?;
        let f = object(&def["function"])?;
        if let Some(v) = field(f, "parameters") {
            validate_value(&Json::Object(c.args.clone()), v, 0)?;
        }
        Ok(())
    }
    pub fn decode(&self, style: Style, mut s: &str) -> Result<Vec<Call>> {
        let mut calls = Vec::new();
        let (start, end) = style.markers();
        while !s.trim().is_empty() {
            let raw = s
                .trim_start()
                .strip_prefix(start)
                .ok_or("Unexpected text after function")?;
            let (body, rest) = raw.split_once(end).ok_or("Unterminated function call")?;
            match style {
                Style::Liquid => calls.extend(literal::parse(body)?),
                Style::Qwen => calls.push(Call::parse(object(&json::parse(body.trim())?)?)?),
            }
            if calls.len() > 32 || (self.single && calls.len() > 1) {
                return Err("Too many tool calls");
            }
            s = rest;
        }
        if calls.is_empty() {
            return Err("No completed function call");
        }
        for c in &calls {
            self.validate(c)?;
        }
        Ok(calls)
    }
}
fn required_string(def: &Json) -> Option<&str> {
    let f = object(object(def).ok()?.get("function")?).ok()?;
    let p = object(f.get("parameters")?).ok()?;
    let Json::Array(required) = p.get("required")? else {
        return None;
    };
    let k = valid_name(required.first()?).ok()?;
    let prop = object(object(p.get("properties")?).ok()?.get(k)?).ok()?;
    (string(prop.get("type")?).ok()? == "string").then_some(k)
}
// Check the common object, array, enum and primitive constraints before exposing
// any generated calls. Clients remain responsible for full schemas and permissions.
fn validate_value(v: &Json, schema: &Json, depth: u8) -> Result<()> {
    if depth > 24 {
        return Err("Tool arguments too deep");
    }
    if let Json::Bool(true) = schema {
        return Ok(());
    }
    let o = object(schema)?;
    if let Some(Json::Array(a)) = field(o, "enum") {
        if !a.contains(v) {
            return Err("Argument outside enum");
        }
    }
    if let Some(Json::Str(k)) = field(o, "type") {
        let ok = match k.as_str() {
            "string" => matches!(v, Json::Str(_)),
            "number" => matches!(v, Json::Number(_)),
            "integer" => matches!(v,Json::Number(s) if !s.contains(['.','e','E'])),
            "boolean" => matches!(v, Json::Bool(_)),
            "null" => matches!(v, Json::Null),
            "object" => matches!(v, Json::Object(_)),
            "array" => matches!(v, Json::Array(_)),
            _ => false,
        };
        if !ok {
            return Err("Incorrect tool argument type");
        }
    }
    if let Json::Object(a) = v {
        if let Some(Json::Array(req)) = field(o, "required") {
            for k in req {
                if !a.contains_key(string(k)?) {
                    return Err("Missing required tool argument");
                }
            }
        }
        let props = field(o, "properties").map(object).transpose()?;
        for (k, v) in a {
            if let Some(child) = props
                .and_then(|p| p.get(k))
                .or_else(|| field(o, "additionalProperties"))
            {
                validate_value(v, child, depth + 1)?;
            }
        }
    }
    if let (Json::Array(a), Some(child)) = (v, field(o, "items")) {
        for v in a {
            validate_value(v, child, depth + 1)?;
        }
    }
    Ok(())
}

// A tiny literal reader for LFM's [name(key=value)] format. No identifiers as
// values other than boolean/null literals, expressions, positional args or eval.
mod literal {
    use super::*;
    const BAD: &str = "Malformed LFM tool call";
    pub fn parse(s: &str) -> Result<Vec<Call>> {
        let mut p = Reader { s, remaining: 8192 };
        p.need('[')?;
        let mut calls = Vec::new();
        loop {
            if calls.len() == 32 {
                return Err(BAD);
            }
            let name = p.name()?;
            p.need('(')?;
            let mut args = Object::new();
            if !p.eat(')') {
                loop {
                    let k = p.name()?;
                    p.need('=')?;
                    if args.insert(k, p.value(0)?).is_some() {
                        return Err(BAD);
                    }
                    if p.eat(')') {
                        break;
                    }
                    p.need(',')?;
                }
            }
            calls.push(Call { name, args });
            if p.eat(']') {
                break;
            }
            p.need(',')?;
        }
        if !p.s.trim().is_empty() {
            return Err(BAD);
        }
        Ok(calls)
    }
    struct Reader<'a> {
        s: &'a str,
        remaining: usize,
    }
    impl Reader<'_> {
        fn eat(&mut self, c: char) -> bool {
            self.s = self.s.trim_start();
            if let Some(rest) = self.s.strip_prefix(c) {
                self.s = rest;
                true
            } else {
                false
            }
        }
        fn need(&mut self, c: char) -> Result<()> {
            if self.eat(c) { Ok(()) } else { Err(BAD) }
        }
        fn name(&mut self) -> Result<String> {
            let s = self.s.trim_start();
            let n = s
                .bytes()
                .take_while(|c| c.is_ascii_alphanumeric() || b"_.-".contains(c))
                .count();
            if n == 0 || n > 128 {
                return Err(BAD);
            }
            self.s = &s[n..];
            Ok(s[..n].into())
        }
        fn string(&mut self) -> Result<String> {
            let mut it = self.s.trim_start().chars();
            let q = it.next().ok_or(BAD)?;
            if !matches!(q, '\'' | '"') {
                return Err(BAD);
            }
            let mut out = String::from("\"");
            while let Some(c) = it.next() {
                if c == q {
                    self.s = it.as_str();
                    out.push('"');
                    let Json::Str(v) = json::parse(&out)? else {
                        return Err(BAD);
                    };
                    return Ok(v);
                }
                if c == '\\' {
                    let esc = it.next().ok_or(BAD)?;
                    if esc != '\'' {
                        out.push('\\');
                    }
                    out.push(esc);
                } else {
                    if c == '"' {
                        out.push('\\');
                    }
                    out.push(c);
                }
            }
            Err(BAD)
        }
        fn value(&mut self, d: u8) -> Result<Json> {
            if d > 24 || self.remaining == 0 {
                return Err(BAD);
            }
            self.remaining -= 1;
            if self.eat('[') {
                let mut a = Vec::new();
                if !self.eat(']') {
                    loop {
                        a.push(self.value(d + 1)?);
                        if self.eat(']') {
                            break;
                        }
                        self.need(',')?;
                    }
                }
                return Ok(Json::Array(a));
            }
            if self.eat('{') {
                let mut o = Object::new();
                if !self.eat('}') {
                    loop {
                        let k = self.string()?;
                        self.need(':')?;
                        if o.insert(k, self.value(d + 1)?).is_some() {
                            return Err(BAD);
                        }
                        if self.eat('}') {
                            break;
                        }
                        self.need(',')?;
                    }
                }
                return Ok(Json::Object(o));
            }
            if self.s.starts_with(['\'', '"']) {
                return self.string().map(Json::Str);
            }
            let n = self.s.find([',', ']', '}', ')']).ok_or(BAD)?;
            let v = self.s[..n].trim_end();
            self.s = &self.s[n..];
            match v {
                "True" => Ok(Json::Bool(true)),
                "False" => Ok(Json::Bool(false)),
                "None" => Ok(Json::Null),
                _ => json::parse(v),
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn liquid_literals_only() {
        let a = literal::parse(
            r#"[read(path='D:\\test', opts={"b": [1,True, None]}, text='it\'s "fine"'), stat()]"#,
        )
        .unwrap();
        assert_eq!(a[0].args["path"], Json::Str(r"D:\test".into()));
        assert_eq!(a[0].args["text"], Json::Str("it's \"fine\"".into()));
        assert_eq!(a.len(), 2);
        for b in [
            "[]",
            "[read(x=1,x=2)]",
            "[f()] trailing",
            "[f(x=g())]",
            "[f(x='a')",
            "[f('x')]",
            "[f(x='\\z')]",
        ] {
            assert!(literal::parse(b).is_err(), "{b}");
        }
    }
}

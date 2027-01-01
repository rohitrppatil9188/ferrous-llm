//! Stateless wire adapters. Normalize into chat messages before common
//! validation so every endpoint enforces the same call/result boundaries.
use super::*;
use Json::{Array, Object as Obj, Str};
type Namespaces = BTreeMap<String, (String, String)>;

fn get<'a>(o: &'a Object, k: &str) -> Result<&'a Json> {
    field(o, k).ok_or("Missing required field")
}
fn name<'a>(o: &'a Object, k: &str) -> Result<&'a str> {
    string(get(o, k)?)
}
fn kind(o: &Object) -> Result<&str> {
    name(o, "type")
}
fn array(v: &Json) -> Result<&[Json]> {
    if let Array(a) = v {
        Ok(a)
    } else {
        Err("Expected array")
    }
}
fn map<const N: usize>(pairs: [(&str, Json); N]) -> Object {
    pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
}
fn text(v: &Json) -> Result<String> {
    if let Str(s) = v {
        return Ok(s.clone());
    }
    let mut out = String::new();
    for part in array(v)? {
        let p = object(part)?;
        if !matches!(kind(p)?, "text" | "input_text" | "output_text") {
            return Err("Unsupported content type. Use text blocks");
        }
        append(&mut out, name(p, "text")?);
    }
    Ok(out)
}
fn message(role: &str, content: String) -> Json {
    Obj(map([("role", Str(role.into())), ("content", Str(content))]))
}
fn call(id: &str, n: &str, args: Json) -> Json {
    Obj(map([
        ("type", Str("function".into())),
        ("id", Str(id.into())),
        (
            "function",
            Obj(map([("name", Str(n.into())), ("arguments", args)])),
        ),
    ]))
}
fn assistant(content: String, calls: Vec<Json>) -> Json {
    let mut m = map([("role", Str("assistant".into())), ("content", Str(content))]);
    if !calls.is_empty() {
        m.insert("tool_calls".into(), Array(calls));
    }
    Obj(m)
}
fn result(id: &str, out: String) -> Json {
    Obj(map([
        ("role", Str("tool".into())),
        ("tool_call_id", Str(id.into())),
        ("content", Str(out)),
    ]))
}
fn function(def: Object) -> Json {
    Obj(map([
        ("type", Str("function".into())),
        ("function", Obj(def)),
    ]))
}
fn choice(n: &str) -> Json {
    function(map([("name", Str(n.into()))]))
}
fn move_key(o: &mut Object, from: &str, to: &str) -> Result<()> {
    if let Some(v) = o.remove(from) {
        if o.insert(to.into(), v).is_some() {
            return Err("Conflicting parameters");
        }
    }
    Ok(())
}
pub(super) fn convert(o: &Object, protocol: Protocol) -> Result<(Object, Namespaces)> {
    let mut ns = Namespaces::new();
    let mut data = o.clone();
    match protocol {
        Protocol::Text | Protocol::Chat => {}
        Protocol::Responses => responses(&mut data, &mut ns)?,
        Protocol::Messages | Protocol::Count => messages(&mut data, protocol == Protocol::Count)?,
    }
    Ok((data, ns))
}
fn translate_tool(t: &Object, ns: Option<&str>, names: &mut Namespaces) -> Result<Json> {
    if kind(t)? != "function" {
        return Err("Only local function tools are supported");
    }
    let mut f = t.clone();
    f.remove("type");
    if let Some(ns) = ns {
        let n = crate::server::tools::valid_name(get(t, "name")?)?;
        let key = format!("{ns}__{n}");
        names.insert(key.clone(), (ns.to_string(), n.to_string()));
        f.insert("name".into(), Str(key));
    }
    Ok(function(f))
}
fn responses(o: &mut Object, names: &mut Namespaces) -> Result<()> {
    if field(o, "previous_response_id").is_some()
        || field(o, "conversation").is_some()
        || boolean(o, "background")? == Some(true)
        || boolean(o, "store")? == Some(true)
    {
        return Err("Stateless server. Use store:false and resend prior input and output items");
    }
    if let Some(v) = field(o, "text") {
        if let Some(f) = field(object(v)?, "format") {
            if kind(object(f)?)? != "text" {
                return Err("Only text output is supported");
            }
        }
    }
    move_key(o, "max_output_tokens", "max_tokens")?;
    let mut m = Vec::new();
    if let Some(instr) = field(o, "instructions") {
        m.push(message("system", string(instr)?.into()));
    }
    let input = get(o, "input")?;
    if let Str(s) = input {
        m.push(message("user", s.clone()));
    } else {
        let mut calls = Vec::new();
        for v in array(input)? {
            let item = object(v)?;
            let ty = field(item, "type")
                .map(string)
                .transpose()?
                .unwrap_or("message");
            if ty == "reasoning" {
                if field(item, "encrypted_content").is_some() {
                    return Err("Encrypted reasoning unsupported");
                }
                continue;
            }
            if ty == "function_call" {
                let mut n = name(item, "name")?.to_owned();
                if let Some(ns) = field(item, "namespace") {
                    n = format!("{}__{n}", string(ns)?);
                }
                calls.push(call(
                    name(item, "call_id")?,
                    &n,
                    get(item, "arguments")?.clone(),
                ));
                continue;
            }
            if !calls.is_empty() {
                m.push(assistant(String::new(), std::mem::take(&mut calls)));
            }
            match ty {
                "message" => m.push(message(name(item, "role")?, text(get(item, "content")?)?)),
                "function_call_output" => {
                    m.push(result(name(item, "call_id")?, text(get(item, "output")?)?))
                }
                _ => return Err("Unsupported Responses input item"),
            }
        }
        if !calls.is_empty() {
            return Err("Missing function output");
        }
    }
    o.insert("messages".into(), Array(m));
    let mut defs = Vec::new();
    for k in ["tools", "additional_tools"] {
        if let Some(v) = field(o, k) {
            for tool in array(v)? {
                let t = object(tool)?;
                if kind(t)? == "namespace" {
                    let ns = crate::server::tools::valid_name(get(t, "name")?)?;
                    for entry in array(get(t, "tools")?)? {
                        defs.push(translate_tool(object(entry)?, Some(ns), names)?);
                    }
                } else {
                    defs.push(translate_tool(t, None, names)?);
                }
            }
        }
    }
    o.insert("tools".into(), Array(defs));
    if let Some(Obj(c)) = field(o, "tool_choice") {
        if kind(c)? != "function" {
            return Err("Only function choices supported");
        }
        o.insert("tool_choice".into(), choice(name(c, "name")?));
    }
    Ok(())
}
fn messages(o: &mut Object, count: bool) -> Result<()> {
    if !count && (field(o, "model").is_none() || field(o, "max_tokens").is_none()) {
        return Err("Messages requires model and max_tokens");
    }
    move_key(o, "stop_sequences", "stop")?;
    let mut m = Vec::new();
    if let Some(sys) = field(o, "system") {
        m.push(message("system", text(sys)?));
    }
    for msg in array(get(o, "messages")?)? {
        let msg = object(msg)?;
        let role = name(msg, "role")?;
        if !matches!(role, "user" | "assistant" | "system") {
            return Err("Invalid Messages role");
        }
        let content = get(msg, "content")?;
        if let Str(s) = content {
            m.push(message(role, s.clone()));
            continue;
        }
        let mut out = String::new();
        let mut calls = Vec::new();
        let mut results = false;
        for block in array(content)? {
            let b = object(block)?;
            match kind(b)? {
                "text" => append(&mut out, name(b, "text")?),
                "tool_use" if role == "assistant" => {
                    let args = get(b, "input")?;
                    object(args)?;
                    calls.push(call(name(b, "id")?, name(b, "name")?, args.clone()));
                }
                "tool_result" if role == "user" && out.is_empty() => {
                    let mut value = field(b, "content")
                        .map(text)
                        .transpose()?
                        .unwrap_or_default();
                    if boolean(b, "is_error")? == Some(true) {
                        value = format!("Tool error: {value}");
                    }
                    m.push(result(name(b, "tool_use_id")?, value));
                    results = true;
                }
                "thinking" | "redacted_thinking" if role == "assistant" => {}
                _ => return Err("Expected text, tool_use or matching tool_result"),
            }
        }
        if role == "assistant" {
            m.push(assistant(out, calls));
        } else if !results || !out.is_empty() {
            m.push(message(role, out));
        }
    }
    o.insert("messages".into(), Array(m));
    if let Some(v) = field(o, "tools") {
        let mut defs = Vec::new();
        for def in array(v)? {
            let t = object(def)?;
            if field(t, "type")
                .map(string)
                .transpose()?
                .is_some_and(|s| s != "custom")
            {
                return Err("Server tools unsupported");
            }
            let mut f = map([
                ("name", get(t, "name")?.clone()),
                ("parameters", get(t, "input_schema")?.clone()),
            ]);
            if let Some(d) = field(t, "description") {
                f.insert("description".into(), d.clone());
            }
            defs.push(function(f));
        }
        o.insert("tools".into(), Array(defs));
    }
    if let Some(v) = field(o, "tool_choice") {
        let c = object(v)?;
        let which = match kind(c)? {
            "tool" => choice(name(c, "name")?),
            "any" => Str("required".into()),
            "none" | "auto" => get(c, "type")?.clone(),
            _ => return Err("Invalid tool_choice type"),
        };
        if let Some(v) = boolean(c, "disable_parallel_tool_use")? {
            o.insert("parallel_tool_calls".into(), Json::Bool(!v));
        }
        o.insert("tool_choice".into(), which);
    }
    Ok(())
}
